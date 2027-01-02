"""Isolated-worker bridge for exact low-bit permutation pull ABIs."""
import ctypes as ct
import os
import time


def native_call(request, library, result_type, cancel_type, terminal_capacity, layer_capacity):
    ternary = bool(request.get("ternary_permutation") or request.get("probe_ternary_peers") or request.get("probe_ternary_modes"))
    affine=bool(request.get("graded_affine"))
    lifted=bool(request.get("lifted_tuple_grade"))
    rolling=bool(request.get("rolling_graded"))
    word_stream=bool(rolling and (request.get("lifted_word_witnesses") if lifted else request.get("affine_word_witnesses") if affine else request.get("permutation_word_witnesses")))
    prefix="mgbfs_lifted_tuple_grade" if lifted else "mgbfs_rolling_graded_affine" if rolling and affine else "mgbfs_rolling_graded_permutation" if rolling else "mgbfs_graded_affine" if affine else "mgbfs_ternary_permutation" if ternary else "mgbfs_graded_permutation"
    mark_fn=getattr(library,prefix+"_pull_v1",None)
    function=getattr(library,prefix+"_traverse_v1",None)
    if mark_fn is None or function is None or mark_fn()!=1:
        return {"unavailable":"LOW_BIT_PERMUTATION_ABI_UNAVAILABLE"}
    if word_stream:
        marker=getattr(library,prefix+"_word_v1",None)
        function=getattr(library,prefix+"_traverse_word_v1",None)
        if marker is None or function is None or marker()!=1:
            return {"unavailable":"POSITIVE_RETURN_WORD_ABI_UNAVAILABLE"}
    u32,u64=ct.c_uint32,ct.c_uint64
    if request.get("probe_ternary_peers") or request.get("probe_ternary_modes"):
        modes=bool(request.get("probe_ternary_modes"))
        if modes:
            mode_marker=getattr(library,prefix+"_peer_modes_v1",None)
            if mode_marker is None or mode_marker()!=1:
                return {"unavailable":"TERNARY_PEER_MODES_ABI_UNAVAILABLE"}
        peers=getattr(library,prefix+("_probe_peer_modes_v1" if modes else "_peers_v1"),None)
        if peers is None:return {"unavailable":"TERNARY_PERMUTATION_PEER_ABI_UNAVAILABLE"}
        world=len(request["devices"]);devs=(u32*world)(*request["devices"])
        matrix=(u32*(world*world))()
        peers.argtypes=[ct.POINTER(u32),u32,ct.POINTER(u32)]
        peers.restype=ct.c_int
        if peers(devs,world,matrix) or any(x not in ((0,1,3) if modes else (0,1)) for x in matrix):
            return {"unavailable":"TERNARY_PERMUTATION_PEER_CAPABILITY_UNAVAILABLE"}
        if modes:
            return {"atomic_peer_access":[[x==3 for x in matrix[i*world:(i+1)*world]] for i in range(world)],
                    "direct_peer_access":[[bool(x&1) for x in matrix[i*world:(i+1)*world]] for i in range(world)]}
        return {"atomic_peer_access":[list(map(bool,matrix[i*world:(i+1)*world])) for i in range(world)]}
    n=request["n"];rows=request["rotation_moves"];world=len(request["devices"])
    devices=(u32*world)(*request["devices"]);ends=(u64*world)(*request["owner_word_ends"])
    moves=None if lifted else (u32*(len(rows)*n*(n+1) if affine else len(rows)*n))(*(v for row in rows for v in row))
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
    token_args=[]
    token_types=[]
    if ternary:
        token_args=[(u32*n)(*request["start_tokens"])]
        token_types=[ct.POINTER(u32)]
    hybrid_args=[];hybrid_types=[]
    requested=request.get("ternary_sparse_entries",0)
    actual=ct.c_uint64(0);statistics=(u64*6)()
    requested_owned=request.get("ternary_sparse_entries_by_rank")
    actual_owned=(u64*world)()
    peer_mode=ct.c_uint32(0)
    dihedral=bool(ternary and request.get("ternary_dihedral"));actual_local=ct.c_uint32(0)
    if dihedral:
        orbit_marker=getattr(library,prefix+"_dihedral_v1",None)
        orbit_function=getattr(library,prefix+"_traverse_dihedral_v1",None)
        if (orbit_marker is None or orbit_function is None
                or orbit_marker()!=request["ternary_dihedral_move_bytes"]):
            return {"unavailable":"TERNARY_DIHEDRAL_ABI_UNAVAILABLE"}
        function=orbit_function
        entries=list(requested_owned or [0]*world)
        heads=list(request.get("ternary_sparse_headroom_by_rank") or [0]*world)
        if requested:
            rank=request["ternary_sparse_rank"]
            entries[rank]=requested;heads[rank]=request["ternary_sparse_headroom"]
        hybrid_types=[ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u32),ct.POINTER(u32)]
        hybrid_args=[(u64*world)(*entries),(u64*world)(*heads),actual_owned,statistics,ct.byref(peer_mode),ct.byref(actual_local)]
    elif ternary and request.get("ternary_serial_peer"):
        mode_marker=getattr(library,prefix+"_peer_modes_v1",None)
        mode_function=getattr(library,prefix+"_traverse_peer_modes_v1",None)
        if mode_marker is None or mode_marker()!=1 or mode_function is None:
            return {"unavailable":"TERNARY_PEER_MODES_ABI_UNAVAILABLE"}
        function=mode_function
        hybrid_types=[ct.POINTER(u32)];hybrid_args=[ct.byref(peer_mode)]
    elif ternary and requested_owned:
        owner_marker=getattr(library,"mgbfs_ternary_permutation_owned_hybrid_v1",None)
        owner_function=getattr(library,"mgbfs_ternary_permutation_traverse_owned_hybrid_v1",None)
        if (owner_marker is not None and owner_function is not None
                and owner_marker()==request["ternary_sparse_metadata_bytes"]):
            function=owner_function
            hybrid_types=[ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64)]
            hybrid_args=[(u64*world)(*requested_owned),
                         (u64*world)(*request["ternary_sparse_headroom_by_rank"]),actual_owned,statistics]
    elif ternary and requested:
        hy_marker=getattr(library,"mgbfs_ternary_permutation_hybrid_v1",None)
        hy_function=getattr(library,"mgbfs_ternary_permutation_traverse_hybrid_v1",None)
        if hy_marker is not None and hy_function is not None and hy_marker()==1:
            function=hy_function
            hybrid_types=[u64,u64,ct.POINTER(u64),ct.POINTER(u64)]
            hybrid_args=[requested,request["ternary_sparse_headroom"],ct.byref(actual),statistics]
    mixed=False;snapshot=False;chunk_snapshot=False
    if ternary and (requested_owned or requested) and hybrid_args:
        chunk_marker=getattr(library,prefix+"_chunk_snapshot_v1",None)
        chunk_function=getattr(library,prefix+"_traverse_chunk_snapshot_v1",None)
        snapshot_marker=getattr(library,prefix+"_snapshot_v1",None)
        snapshot_function=getattr(library,prefix+"_traverse_snapshot_v1",None)
        chunk_snapshot=chunk_marker is not None and chunk_function is not None and chunk_marker()==9
        if chunk_snapshot or snapshot_marker is not None and snapshot_function is not None and snapshot_marker()==8:
            snapshot=True;mixed=True;function=chunk_function if chunk_snapshot else snapshot_function
            statistics=(u64*(9 if chunk_snapshot else 8))()
            entries=list(requested_owned or [0]*world)
            heads=list(request.get("ternary_sparse_headroom_by_rank") or [0]*world)
            if requested:
                rank=request["ternary_sparse_rank"]
                entries[rank]=requested;heads[rank]=request["ternary_sparse_headroom"]
            hybrid_types=[ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),
                          u32,ct.POINTER(u32),ct.POINTER(u32)]
            hybrid_args=[(u64*world)(*entries),(u64*world)(*heads),
                         actual_owned,statistics,int(dihedral),ct.byref(peer_mode),ct.byref(actual_local)]
        elif requested_owned:
            mixed_marker=getattr(library,prefix+"_mixed_v1",None)
            mixed_function=getattr(library,prefix+"_traverse_mixed_v1",None)
            if mixed_marker is not None and mixed_function is not None and mixed_marker()==7:
                mixed=True;function=mixed_function;statistics=(u64*7)()
                hybrid_types=[ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),
                              u32,ct.POINTER(u32),ct.POINTER(u32)]
                hybrid_args=[(u64*world)(*requested_owned),(u64*world)(*request["ternary_sparse_headroom_by_rank"]),
                             actual_owned,statistics,int(dihedral),ct.byref(peer_mode),ct.byref(actual_local)]
    clock_marker=getattr(library,prefix+"_clock_v1",None)
    clock_function=getattr(library,prefix+"_traverse_clock_v1",None)
    timed=rolling or (clock_marker is not None and clock_function is not None and clock_marker()==1)
    # A soft pilot deadline does not turn an unbounded production mode
    # into a different sparse/scan mode. Finite-production identity is
    # carried through the pilot request explicitly.
    bounded=bool(timed and deadline is not None and
                 (request.get("low_bit_bounded_finite") or request.get("max_seconds") is not None
                  or request.get("work_deadline") is not None))
    commits=(u64*len(layers))();modes=(u32*len(layers))();scan_stop=ct.c_uint32(0);clock_types=[]
    costs=None
    if timed:
        if ternary and requested_owned:
            owner_marker=getattr(library,prefix+"_owned_hybrid_v1",None)
            if owner_marker is None or owner_marker()!=request["ternary_sparse_metadata_bytes"]:
                return {"unavailable":"TERNARY_OWNED_HYBRID_METADATA_UNAVAILABLE"}
        if not rolling:function=clock_function
        clock_types=[ct.POINTER(u64),ct.POINTER(u32),u64,ct.POINTER(u32)]
        if ternary:
            entries=list(requested_owned or [0]*world)
            heads=list(request.get("ternary_sparse_headroom_by_rank") or [0]*world)
            if requested:
                rank=request["ternary_sparse_rank"]
                entries[rank]=requested;heads[rank]=request["ternary_sparse_headroom"]
            statistics=(u64*9)();mixed=snapshot=chunk_snapshot=True
            hybrid_types=[ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),
                          u32,u32,ct.POINTER(u32),ct.POINTER(u32)]
            hybrid_args=[(u64*world)(*entries),(u64*world)(*heads),actual_owned,statistics,
                         int(dihedral),int(dihedral or request.get("ternary_serial_peer",False)),
                         ct.byref(peer_mode),ct.byref(actual_local)]
            cost_marker=getattr(library,prefix+"_cost_v1",None)
            cost_function=getattr(library,prefix+"_traverse_cost_v1",None)
            if cost_marker is not None and cost_function is not None and cost_marker()==29:
                try:costs=(u64*(len(layers)*29))()
                except (MemoryError,OverflowError):costs=None
                if costs is not None:
                    function=cost_function;clock_types.append(ct.POINTER(u64))
    graded_request=not ternary and "graded_push_core" in request
    graded_native=False;graded_types=[];graded_args=[]
    graded_core=(u64*world)();graded_snapshot=(u64*world)();graded_flags=ct.c_uint32(0);graded_stats=(u64*8)()
    if timed and graded_request and not lifted:
        push_marker=getattr(library,prefix+"_push_v1",None)
        push_function=getattr(library,prefix+"_traverse_push_v1",None)
        if push_marker is not None and push_function is not None and push_marker()==request["graded_push_metadata_bytes"]:
            graded_native=True;function=push_function
            graded_types=[ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),
                          ct.POINTER(u64),ct.POINTER(u32),ct.POINTER(u64)]
            graded_args=[(u64*world)(*request["graded_push_core"]),(u64*world)(*request["graded_push_snapshot"]),
                         (u64*world)(*request["graded_push_headroom"]),graded_core,graded_snapshot,
                         ct.byref(graded_flags),graded_stats]
    compact_rows=None;graded_aux=(u64*world)()
    if graded_native and "graded_push_auxiliary" in request:
        compact_marker=getattr(library,prefix+"_compact_push_v1",None)
        compact_function=getattr(library,prefix+"_traverse_compact_push_v1",None)
        if (compact_marker is not None and compact_function is not None and
                compact_marker()==request["graded_push_compact_metadata_bytes"]):
            try:compact_rows=(u64*((len(layers)+1)*world*4))()
            except (MemoryError,OverflowError):compact_rows=None
            if compact_rows is not None:
                function=compact_function
                graded_types.extend([ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64)])
                graded_args.extend([(u64*world)(*request["graded_push_auxiliary"]),graded_aux,compact_rows])
    if lifted and graded_request:
        compact_marker=getattr(library,prefix+("_word_push_v1" if word_stream else "_rolling_push_v1" if request["rolling_history"]>1 else "_compact_push_v1"),None)
        compact_function=getattr(library,prefix+("_traverse_word_push_v1" if word_stream else "_traverse_compact_push_v1"),None)
        if (compact_marker is not None and compact_function is not None
                and compact_marker()==request["graded_push_compact_metadata_bytes"]):
            try:compact_rows=(u64*((len(layers)+1)*world*4))()
            except (MemoryError,OverflowError):compact_rows=None
            if compact_rows is not None:
                graded_native=True;function=compact_function
                graded_types=[ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),
                              ct.POINTER(u64),ct.POINTER(u32),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64)]
                graded_args=[(u64*world)(*request["graded_push_core"]),(u64*world)(*request["graded_push_snapshot"]),
                    (u64*world)(*request["graded_push_headroom"]),graded_core,graded_snapshot,ct.byref(graded_flags),graded_stats,
                    (u64*world)(*request["graded_push_auxiliary"]),graded_aux,compact_rows]
    if rolling:
        graded_types.append(u32);graded_args.append(request["rolling_history"])
    if lifted and graded_native:
        fwd=request["lifted_forward_program"]
        graded_types.extend([ct.POINTER(u32),u64,u32,u32,u64,u64])
        graded_args.extend([(u32*len(fwd))(*fwd),len(fwd),request["lifted_forward_states"],
                            request["lifted_forward_edges"],request["lifted_pair_work"],request["lifted_pair_nodes"]])
    graded_costs=None;graded_cost_version=1
    rolling_sparse=False
    if rolling and not lifted and graded_request and not bounded:
        stem="word_push" if word_stream else "rolling_push"
        for version in (3,2,1):
            marker=getattr(library,prefix+"_"+stem+f"_v{version}",None)
            arm=getattr(library,prefix+"_traverse_"+stem+f"_v{version}",None)
            if marker is not None and arm is not None and marker()==request["graded_push_compact_metadata_bytes"]:
                graded_cost_version=version;break
        if marker is not None and arm is not None and marker()==request["graded_push_compact_metadata_bytes"]:
            if __package__:
                from .graded_layer_cost import FIELDS as graded_cost_fields
            else:
                from graded_layer_cost import FIELDS as graded_cost_fields
            try:
                compact_rows=(u64*((len(layers)+1)*world*4))()
                graded_costs=(u64*((len(layers)+1)*len(graded_cost_fields)))()
            except (MemoryError,OverflowError):compact_rows=graded_costs=None
            if compact_rows is not None:
                rolling_sparse=True;graded_native=True;function=arm
                graded_types.extend([ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64),
                                     ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u32),
                                     ct.POINTER(u64),ct.POINTER(u64),ct.POINTER(u64)])
                graded_args.extend([(u64*world)(*request["graded_push_core"]),(u64*world)(*request["graded_push_auxiliary"]),
                    (u64*world)(*request["graded_push_headroom"]),graded_core,graded_aux,ct.byref(graded_flags),
                    graded_stats,compact_rows,graded_costs])
    if compact_rows is not None and graded_native and not rolling_sparse:
        if __package__:
            from .graded_layer_cost import FIELDS as graded_cost_fields
        else:
            from graded_layer_cost import FIELDS as graded_cost_fields
        stem="word_cost" if word_stream else "compact_cost"
        for version in ((3,2,1) if request.get("rolling_history",1)>1 else (2,1)):
            cost_marker=getattr(library,prefix+"_"+stem+f"_v{version}",None)
            cost_function=getattr(library,prefix+"_traverse_"+stem+f"_v{version}",None)
            if cost_marker is not None and cost_function is not None and cost_marker()==len(graded_cost_fields):
                graded_cost_version=version;break
        if cost_marker is not None and cost_function is not None and cost_marker()==len(graded_cost_fields):
            try:graded_costs=(u64*((len(layers)+1)*len(graded_cost_fields)))()
            except (MemoryError,OverflowError):graded_costs=None
            if graded_costs is not None:
                function=cost_function;graded_types.append(ct.POINTER(u64));graded_args.append(graded_costs)
    if lifted:
        program=request["lifted_program"];suffix=request["lifted_suffix"];witnesses=request["lifted_witnesses"]
        initial_types=[u32,u32,u32,u32,u32,u32,u64,ct.POINTER(u32),u64,ct.POINTER(u64),u64,
                       ct.POINTER(u64),u64,u64,u64]
        initial_args=[request["lifted_period"],n,request["lifted_labels"],request["lifted_states"],
            request["lifted_edges"],request["lifted_phases"],request["rank_domain"],
            (u32*len(program))(*program),len(program),(u64*len(suffix))(*suffix),len(suffix),
            (u64*len(witnesses))(*witnesses),len(witnesses),request["lifted_return_work"],request["lifted_return_nodes"]]
    elif affine:
        initial_types=[u32,u32,u32,ct.POINTER(u32),ct.POINTER(u32),ct.POINTER(u32),u32,ct.POINTER(u64 if rolling else u32)]
        initial_args=[request["affine_modulus"],request["affine_period"],n,
            (u32*n)(*request["affine_divisors"]),(u32*n)(*request["affine_coefficients"]),
            moves,len(rows),((u64*len(request["affine_witnesses"])) if word_stream else (u64*(2*len(rows))) if rolling else (u32*len(rows)))(*request["affine_witnesses"])]
        if word_stream:
            initial_types.append(u64);initial_args.append(len(request["affine_witnesses"]))
    else:
        initial_types=[u32,*token_types,ct.POINTER(u32),u32];initial_args=[n,*token_args,moves,len(rows)]
        if word_stream:
            words=request["permutation_word_witnesses"]
            initial_types.extend([ct.POINTER(u64),u64]);initial_args.extend([(u64*len(words))(*words),len(words)])
    function.argtypes=[*initial_types,ct.POINTER(u32),u32,ct.POINTER(u64),
                       ct.POINTER(u64),u32,ct.POINTER(u64),ct.POINTER(u64),u32,
                       ct.POINTER(result_type),cancel_type,ct.c_void_p,ct.c_char_p,ct.c_size_t,ct.POINTER(u64),*hybrid_types,*clock_types,*graded_types]
    function.restype=ct.c_int
    mark("READY",0)
    # Native steady duration is sampled immediately before entry, with
    # the original callback still checking the absolute worker deadline.
    clock_args=[]
    if timed:
        budget=min(2**64-2,max(0,int((deadline-time.monotonic())*1e9))) if bounded else 2**64-1
        clock_args=[commits,modes,budget,ct.byref(scan_stop)]
        if costs is not None:clock_args.append(costs)
    code=function(*initial_args,devices,world,ends,layers,len(layers),
                  previous,terminal,terminal_capacity,ct.byref(result),cancel,None,error,len(error),allocated,*hybrid_args,*clock_args,*graded_args)
    mark("RETURNED",result.layer_count)
    if code:
        message=error.value.decode(errors="replace")
        if ("out of memory" in message.lower() or "peer access" in message.lower() or "peer atomics" in message.lower() or
                message.startswith(("lifted return proof deferred","rolling affine return proof deferred","rolling permutation return proof deferred","cudaDeviceEnablePeerAccess","graded pull warp geometry","ternary pull warp geometry"))):
            return {"unavailable":message}
        raise RuntimeError(f"GRADED_PERMUTATION_NATIVE_FAILURE {code}: {message}")
    if result.layer_count>len(layers):raise RuntimeError("GRADED_PERMUTATION_INVALID_LAYER_COUNT")
    def ids(array,count):
        if count==2**32-1:return None
        if count>len(array):raise RuntimeError("GRADED_PERMUTATION_INVALID_EVIDENCE_COUNT")
        return array[:count]
    sparse=None
    if ternary and requested_owned:
        sparse=dict(requested_entries_by_rank=list(requested_owned),actual_entries_by_rank=list(actual_owned),
                    statistics=list(statistics[:6]) if hybrid_args else None)
        if mixed:sparse["mixed_layers"]=statistics[6]
        if snapshot:sparse["snapshot_layers"]=statistics[7]
        if chunk_snapshot:sparse["chunk_snapshot_layers"]=statistics[8]
    elif ternary and requested:
        # The old exact ABI remains usable if the library changed after
        # discovery. Do not invent counters that it did not return.
        sparse=dict(requested_entries=requested,actual_entries=actual_owned[request["ternary_sparse_rank"]] if dihedral or snapshot else actual.value,
                    statistics=list(statistics[:6]) if hybrid_args else None)
        if snapshot:
            if statistics[6]:raise RuntimeError("TERNARY_SINGLE_OWNER_MIXED_RECEIPT")
            sparse["snapshot_layers"]=statistics[7]
        if chunk_snapshot:sparse["chunk_snapshot_layers"]=statistics[8]
    clock_receipt=None;commit_seconds=None;commit_modes=None;phase_rows=None
    if timed:
        values=commits[:result.layer_count];commit_modes=modes[:result.layer_count]
        if (any(a>b for a,b in zip(values,values[1:])) or (values and values[-1]>result.wall_ns)
                or scan_stop.value not in (0,1,2) or bool(scan_stop.value)!=(result.status==1)
                or scan_stop.value==2 and not bounded):
            raise RuntimeError("LOW_BIT_NATIVE_COMMIT_CLOCK_RECEIPT")
        if (commit_modes and commit_modes[0]!=0 or any(
                m<1 or m>63 or not m&3 or (m&60 and not m&2) or (m&8 and not m&4)
                or ((bounded or not ternary and not graded_native) and m!=1) for m in commit_modes[1:])):
            raise RuntimeError("LOW_BIT_NATIVE_COMMIT_MODE_RECEIPT")
        if bounded and sparse is not None and (any(sparse.get("actual_entries_by_rank",[]))
                or sparse.get("actual_entries",0) or sparse["statistics"][0]):
            raise RuntimeError("LOW_BIT_NATIVE_BOUNDED_SPARSE_RECEIPT")
        if costs is not None:
            if __package__:
                from .ternary_layer_cost import validate_phase_rows
            else:
                from ternary_layer_cost import validate_phase_rows
            phase_rows=validate_phase_rows(costs[:result.layer_count*29],layers[:result.layer_count],
                                           values,commit_modes,request,sparse,terminal_capacity)
        commit_seconds=[v/1e9 for v in values]
        clock_receipt=dict(mode="COOPERATIVE_PURE_PULL" if bounded else "LAYER_BOUNDARY",
            stop={0:"NONE",1:"EXPIRED_OR_CANCELLED",2:"OBSERVED_CHUNK_DEFERRED"}[scan_stop.value],
            sparse_deferred=bool(bounded and ternary and (requested_owned or requested)),
            current_sample_omitted=bool(bounded and values and layers[result.layer_count-1]<=terminal_capacity
                                        and result.terminal_count==2**32-1),
            previous_sample_omitted=bool(bounded and len(values)>1 and layers[result.layer_count-2]<=terminal_capacity
                                        and result.penultimate_count==2**32-1))
    graded_receipt=None
    if graded_request:
        if __package__:
            from .graded_plane_push import validate_receipt
        else:
            from graded_plane_push import validate_receipt
        if compact_rows is not None:
            if __package__:
                from .graded_plane_push import validate_compact_receipt
            else:
                from graded_plane_push import validate_compact_receipt
            terminal=bool(graded_stats[7])
            # Only the new ABI may provisionally authorize a nonlogical push;
            # the full independent phase verifier below must confirm it.
            empirical_push=()
            if graded_costs is not None and graded_cost_version==3:
                if __package__:
                    from .graded_layer_cost import FIELDS
                else:
                    from graded_layer_cost import FIELDS
                empirical_push=tuple(i for i in range(1,result.layer_count+terminal)
                    if graded_costs[i*len(FIELDS)+FIELDS.index("decision")]==2)
            graded_receipt=validate_compact_receipt(request,list(graded_core),list(graded_aux),graded_flags.value,
                compact_rows[:(result.layer_count+terminal)*world*4],layers[:result.layer_count],commit_modes,
                result.status,result.states,bounded,graded_stats[7],empirical_push_layers=empirical_push)
        else:
            graded_receipt=validate_receipt(request,list(graded_core),list(graded_snapshot),graded_flags.value,
                list(graded_stats) if graded_native else None,layers[:result.layer_count],commit_modes,
                result.status,result.states,bounded)
    graded_phase_rows=None
    if graded_costs is not None:
        if __package__:
            from .graded_layer_cost import validate_phase_rows,FIELDS
        else:
            from graded_layer_cost import validate_phase_rows,FIELDS
        terminal=bool(graded_stats[7])
        graded_phase_rows=validate_phase_rows(
            graded_costs[:(result.layer_count+terminal)*len(FIELDS)],layers[:result.layer_count],
            commits[:result.layer_count],commit_modes,request,graded_receipt,result.wall_ns,terminal_capacity,cost_version=graded_cost_version)
    return dict(layers=layers[:result.layer_count],status=result.status,states=result.states,ternary_sparse=sparse,
                ternary_peer_mode=peer_mode.value if peer_mode.value else None,ternary_dihedral=dihedral,
                ternary_dihedral_local_generators=actual_local.value if dihedral else None,
                graded_permutation=not ternary and not affine and not lifted,lifted_tuple_grade=lifted,rolling_history=request["rolling_history"] if rolling else None,graded_affine=affine,ternary_permutation=ternary,allocated_bytes=allocated[:],sampled_used_bytes=allocated[:],
                wall_ns=result.wall_ns,frontier_peak_bytes=result.frontier_peak_bytes,
                previous_ids=ids(previous,result.penultimate_count),terminal_ids=ids(terminal,result.terminal_count),
                sent_bytes=result.sent_bytes,sent_messages=result.sent_messages,
                # Direct peer loads are not counted as explicit sends.
                peer_bytes=None,layer_committed_seconds=commit_seconds,
                layer_commit_clock="NATIVE_STEADY_INCLUDING_PRIOR_ID_EXTRACTION" if timed else None,
                layer_commit_modes=commit_modes,ternary_layer_phase_costs=phase_rows,graded_plane_push=graded_receipt,graded_layer_phase_costs=graded_phase_rows,
                graded_layer_cost_version=graded_cost_version if graded_phase_rows is not None else None,
                low_bit_scan_budget=clock_receipt)
