"""Checked complete expansion times for exact cyclic-grade push/pull.

The only adaptive override uses a conditional same-invocation work-scaling
envelope for comparable single-owner zero/full-snapshot expansions.
No synthetic measurements or cross-device speed priors are introduced.
"""
if __package__:
    from .graded_plane_push import compact_geometry_bytes
else:
    from graded_plane_push import compact_geometry_bytes

FIELDS=("total_ns","sample_ns","prepare_ns","push_ns","clear_ns","pull_ns","count_ns",
        "prepare_words","snapshot_payload_bytes","copied_old_words","source_scan_words",
        "push_edges","pull_words","pull_neutral","clear_old","old","current","following",
        "mode","kind","decision","push_lo","push_hi","pull_lo","pull_hi",
        "prepare_mask_lo","prepare_mask_hi","chunk_mask_lo","chunk_mask_hi","prepare_failed")
_U64=2**64-1


def _scale_envelope(samples):
    if not samples:return None
    return min(min(t,t*a//b) for t,a,b,c,d in samples),max(max(t,min(_U64,(t*c+d-1)//d)) for t,a,b,c,d in samples)


def validate_phase_rows(flat,layers,commits,modes,request,receipt,wall_ns,sample_capacity):
    def fail():raise RuntimeError("GRADED_PHASE_COST_RECEIPT")
    width=len(FIELDS);n=len(layers);records=receipt["owner_layer_rows"]
    if len(flat)!=len(records)*width or len(commits)!=n or len(modes)!=n or not n or any(flat[:width]):
        fail()
    if any(type(v) is not int or not 0<=v<=_U64 for v in flat):fail()
    period=request.get("lifted_period",request.get("affine_period",2))
    C=request["rank_domain"]//period;ends=request["owner_word_ends"]
    words=[b-a for a,b in zip((0,*ends),ends)]
    history=request.get("rolling_history",1);slots=request.get("rolling_slots",32)
    sizes=[max(0,min(C,slots*b)-slots*a) for a,b in zip((0,*ends),ends)]
    active=[i for i,w in enumerate(words) if w];active_mask=sum(1<<i for i in active)
    labels=request["lifted_labels"] if request.get("lifted_tuple_grade") else len(request["rotation_moves"]) if request.get("graded_affine") else len({
        tuple(row) for row in request["rotation_moves"] if any(j!=v for j,v in enumerate(row))})
    aux=receipt["actual_auxiliary_bytes_by_rank"];out=[]
    for i,owners in enumerate(records[1:],1):
        r=dict(zip(FIELDS,flat[i*width:(i+1)*width]))
        old=sum(layers[i-j*period] for j in range(1,min(history,i//period)+1))
        f=layers[i-1];following=layers[i] if i<n else 0
        mode=modes[i] if i<n else receipt["empty_terminal_mode"]
        interval=(commits[i] if i<n else wall_ns)-commits[i-1]
        if (r["old"]!=old or r["current"]!=f or r["following"]!=following or r["mode"]!=mode or
            r["total_ns"]>interval or sum(r[x] for x in FIELDS[1:7])>r["total_ns"]):
            fail()
        prep=r["prepare_mask_lo"]+(r["prepare_mask_hi"]<<64)
        chunk=r["chunk_mask_lo"]+(r["chunk_mask_hi"]<<64)
        if prep&~active_mask or chunk&~prep or r["prepare_failed"]>len(active):fail()
        prep_min=prep_max=prep_words=copy_words=push_words=pull_words=pull_neutral=clear=0
        for j,(m,p,cur,got) in enumerate(owners):
            prepared=bool(prep>>j&1);chunked=bool(chunk>>j&1)
            reused=records[i-history*period][j][3] if i>=history*period else 0
            if m in (4,5) and (not prepared or chunked!=(m==5)):fail()
            if prepared:
                bound=compact_geometry_bytes(sizes[j],reused)
                if not reused or bound is None or bound>aux[j] or aux[j]>=4*words[j]:fail()
                if m not in (4,5) and not r["prepare_failed"]:fail()
                prep_min+=bound;prep_max+=aux[j];prep_words+=words[j]*(1 if chunked else 2)
            if m==3:copy_words+=words[j]
            if m>=4 or history>1 and m==3:clear+=reused
            if mode&2 and cur:push_words+=words[j]
            if m==1:pull_words+=words[j];pull_neutral+=sizes[j]-p
        expect=dict(prepare_words=prep_words,copied_old_words=copy_words,source_scan_words=push_words,
                    push_edges=labels*f if mode&2 else 0,pull_words=pull_words,pull_neutral=pull_neutral,clear_old=clear)
        if any(r[k]!=min(_U64,v) for k,v in expect.items()) or not min(_U64,prep_min)<=r["snapshot_payload_bytes"]<=min(_U64,prep_max):fail()
        if (not mode&2 and (r["push_ns"] or r["clear_ns"]) or not mode&1 and r["pull_ns"] or
                (prep or r["prepare_failed"]) and not receipt["core_admitted"]):fail()
        kind=owners[active[0]][0] if len(active)==1 and mode&2 else 0
        if r["kind"]!=kind or r["decision"] not in (0,1):fail()
        bounds=(r["push_lo"],r["push_hi"],r["pull_lo"],r["pull_hi"])
        if any(bounds):
            potential=2 if not old else 3
            if (history!=1 or len(active)!=1 or not receipt["core_admitted"] or f<=sample_capacity
                    or not labels or labels*f>=C-old or labels*f>_U64 or labels*(C-old)>_U64
                    or potential==3 and aux[active[0]]!=4*words[active[0]]):
                fail()
            push=[];pull=[]
            for prior in out:
                if prior["current"]<=sample_capacity or prior["prepare_failed"] or not prior["total_ns"]:continue
                if prior["mode"]==2 and prior["kind"]==potential:
                    e0=labels*prior["current"]
                    if e0<=_U64:push.append((prior["total_ns"],labels*f,e0,labels*f,e0))
                elif prior["mode"]==1 and (3 if prior["old"] else 2)==potential:
                    N0=prior["pull_neutral"]
                    if 0<N0 and labels*N0<=_U64:pull.append((prior["total_ns"],C-old,labels*N0,labels*(C-old),N0))
            pb=_scale_envelope(push);qb=_scale_envelope(pull)
            if pb is None or qb is None or bounds!=(*pb,*qb):fail()
            override=qb[1]<pb[0]
            if bool(r["decision"])!=override or override and mode!=1 or not override and mode!=2:fail()
        elif r["decision"]:fail()
        out.append(r)
    return out
