"""Isolated-worker bridge for the graded ABI; no physical GPU claim."""
import ctypes as ct
import os
import time


def native_call(request, library, result_type, cancel_type, terminal_capacity, layer_capacity):
    mark_fn=getattr(library,"mgbfs_graded_permutation_pull_v1",None)
    function=getattr(library,"mgbfs_graded_permutation_traverse_v1",None)
    if mark_fn is None or function is None or mark_fn()!=1:
        return {"unavailable":"GRADED_PERMUTATION_ABI_UNAVAILABLE"}
    u32,u64=ct.c_uint32,ct.c_uint64
    n=request["n"];rows=request["rotation_moves"];world=len(request["devices"])
    devices=(u32*world)(*request["devices"]);ends=(u64*world)(*request["owner_word_ends"])
    moves=(u32*(len(rows)*n))(*(v for row in rows for v in row))
    layers=(u64*request.get("pilot_layers",layer_capacity))()
    previous,terminal=(u64*terminal_capacity)(),(u64*terminal_capacity)()
    allocated=(u64*world)()
    result=result_type();error=ct.create_string_buffer(4096)
    deadline=request.get("work_deadline")
    if request.get("max_seconds") is not None:
        end=time.monotonic()+request["max_seconds"]
        deadline=end if deadline is None else min(deadline,end)
    soft=request.get("pilot_soft_deadline")
    if soft is not None:deadline=soft if deadline is None else min(deadline,soft)
    dispatch=request.get("progress_dispatch");marked=0
    def mark(event,count):
        if dispatch is not None:
            try:os.write(2,f"\nMGBFS_PROGRESS {event} {time.monotonic()-dispatch} {count}\n".encode())
            except OSError:pass
    @cancel_type
    def cancel(_):
        nonlocal marked
        if result.layer_count>marked:
            marked=result.layer_count;mark("LAYER",marked)
        return int(deadline is not None and time.monotonic()>=deadline)
    function.argtypes=[u32,ct.POINTER(u32),u32,ct.POINTER(u32),u32,ct.POINTER(u64),
                       ct.POINTER(u64),u32,ct.POINTER(u64),ct.POINTER(u64),u32,
                       ct.POINTER(result_type),cancel_type,ct.c_void_p,ct.c_char_p,ct.c_size_t,ct.POINTER(u64)]
    function.restype=ct.c_int
    mark("READY",0)
    code=function(n,moves,len(rows),devices,world,ends,layers,len(layers),
                  previous,terminal,terminal_capacity,ct.byref(result),cancel,None,error,len(error),allocated)
    mark("RETURNED",result.layer_count)
    if code:
        message=error.value.decode(errors="replace")
        if ("out of memory" in message.lower() or "peer access" in message.lower() or
                message.startswith(("cudaDeviceEnablePeerAccess","graded pull warp geometry"))):
            return {"unavailable":message}
        raise RuntimeError(f"GRADED_PERMUTATION_NATIVE_FAILURE {code}: {message}")
    if result.layer_count>len(layers):raise RuntimeError("GRADED_PERMUTATION_INVALID_LAYER_COUNT")
    def ids(array,count):
        if count==2**32-1:return None
        if count>len(array):raise RuntimeError("GRADED_PERMUTATION_INVALID_EVIDENCE_COUNT")
        return array[:count]
    return dict(layers=layers[:result.layer_count],status=result.status,states=result.states,
                graded_permutation=True,allocated_bytes=allocated[:],sampled_used_bytes=allocated[:],
                wall_ns=result.wall_ns,frontier_peak_bytes=result.frontier_peak_bytes,
                previous_ids=ids(previous,result.penultimate_count),terminal_ids=ids(terminal,result.terminal_count),
                sent_bytes=result.sent_bytes,sent_messages=result.sent_messages,
                # Direct peer loads are not counted as explicit sends.
                peer_bytes=None,layer_committed_seconds=None)
