"""Validate actual native ternary phase receipts, not simulated timings."""
FIELDS=("total_ns","prepare_ns","sample_ns","push_ns","clear_ns","pull_ns",
        "prepare_words","snapshot_payload_bytes","source_scan_words","push_edges",
        "pull_words","pull_neutral","clear_previous","previous","current","following",
        "push_owners","pull_owners","decision","push_lo","push_hi","pull_lo","pull_hi",
        "push_mask_lo","push_mask_hi","pull_mask_lo","pull_mask_hi","scan_mask_lo","scan_mask_hi")


def _bracket(samples,a,b):
    lower=[t for x,y,t in samples if x<=a and y<=b]
    upper=[t for x,y,t in samples if x>=a and y>=b]
    if not lower or not upper or max(lower)>min(upper):return None
    return min(lower),max(upper)


def validate_phase_rows(flat,layers,commits,modes,request,sparse,sample_capacity=None):
    def fail():raise RuntimeError("TERNARY_PHASE_COST_RECEIPT")
    n=len(layers);width=len(FIELDS)
    if len(flat)!=n*width or len(commits)!=n or len(modes)!=n or any(type(v) is not int or v<0 for v in flat):
        fail()
    if n and any(flat[:width]):fail()
    ends=request["owner_word_ends"];words=ends[-1]
    active_mask=sum((1<<i) for i,(a,b) in enumerate(zip([0,*ends],ends)) if b>a)
    active=active_mask.bit_count()
    k=len({tuple(row) for row in request["rotation_moves"] if any(j!=v for j,v in enumerate(row))})
    if sparse is None:scratch=0;entries=0
    else:
        entries=sum(sparse.get("actual_entries_by_rank",[])) if "actual_entries_by_rank" in sparse else sparse["actual_entries"]
        scratch=entries*request["ternary_sparse_id_bytes"]
    domain=request.get("rank_domain")
    if domain is None:
        from math import factorial
        from collections import Counter
        domain=factorial(request["n"])
        for count in Counter(request["start_tokens"]).values():domain//=factorial(count)
    output=[];valid=entries>=1;push_samples=[];pull_samples=[]
    for i in range(1,n):
        r=dict(zip(FIELDS,flat[i*width:(i+1)*width]));m=modes[i];p=layers[i-2] if i>=2 else 0
        f=layers[i-1];following=layers[i];neutral=domain-p-f
        push_mask=r["push_mask_lo"]+(r["push_mask_hi"]<<64)
        pull_mask=r["pull_mask_lo"]+(r["pull_mask_hi"]<<64)
        scan_mask=r["scan_mask_lo"]+(r["scan_mask_hi"]<<64)
        if (push_mask&pull_mask or push_mask|pull_mask!=active_mask or scan_mask&~active_mask
                or push_mask.bit_count()!=r["push_owners"] or pull_mask.bit_count()!=r["pull_owners"]
                or bool(scan_mask)!=bool(m&32)
                or r["pull_words"]!=sum(b-a for rank,(a,b) in enumerate(zip([0,*ends],ends)) if pull_mask>>rank&1)
                or r["source_scan_words"]!=sum(b-a for rank,(a,b) in enumerate(zip([0,*ends],ends)) if scan_mask>>rank&1)):
            fail()
        if (r["previous"]!=p or r["current"]!=f or r["following"]!=following
                or r["total_ns"]>commits[i]-commits[i-1]
                or sum(r[key] for key in ("prepare_ns","sample_ns","push_ns","clear_ns","pull_ns"))>r["total_ns"]
                or r["push_owners"]+r["pull_owners"]!=active
                or bool(r["push_owners"])!=bool(m&2) or bool(r["pull_owners"])!=bool(m&1)
                or r["prepare_words"]>2*words or r["snapshot_payload_bytes"]>scratch
                or r["source_scan_words"]>words or bool(r["source_scan_words"])!=bool(m&32)
                or r["clear_previous"]>p or r["pull_words"]>words or r["pull_neutral"]>neutral
                or r["push_edges"]!=(k*f if m&2 else 0)
                or (not m&2 and any(r[key] for key in ("push_ns","clear_ns","clear_previous","source_scan_words",
                                                       "snapshot_payload_bytes","prepare_words")))
                or (not m&1 and any(r[key] for key in ("pull_ns","pull_words","pull_neutral")))
                or (m&3==1 and (r["pull_words"]!=words or r["pull_neutral"]!=neutral))
                or (m&3==2 and r["clear_previous"]!=p)
                or (not m&4 and r["snapshot_payload_bytes"])
                or (not m&20 and r["prepare_words"])
                or r["decision"] not in (0,1,2)):
            fail()
        bounds=(r["push_lo"],r["push_hi"],r["pull_lo"],r["pull_hi"])
        if any(bounds) and (not all(bounds) or bounds[0]>bounds[1] or bounds[2]>bounds[3]):fail()
        if r["decision"] and (active!=1 or m not in (1,2) or not all(bounds)
                or r["decision"]==1 and (m!=2 or not bounds[1]<bounds[2])
                or r["decision"]==2 and (m!=1 or p+f!=entries or not bounds[3]<bounds[0])):
            fail()
        if sample_capacity is not None and active==1:
            simple=valid and f>sample_capacity and p+f<=entries and k and k*f<2**64
            if any(bounds):
                if not simple:fail()
                push=_bracket(push_samples,k*f,p);pull=_bracket(pull_samples,neutral,domain-f)
                if push is None or pull is None or (*push,*pull)!=bounds:fail()
                expected=1 if push[1]<pull[0] else 2 if p+f==entries and pull[1]<push[0] else 0
                if r["decision"]!=expected:fail()
            # An absent range can be native memory refusal; never infer
            # a selected comparison from silence.
            if simple and m in (1,2) and r["total_ns"]:
                (push_samples if m==2 else pull_samples).append(
                    (k*f,p,r["total_ns"]) if m==2 else (neutral,domain-f,r["total_ns"]))
            valid=bool(m&2 and not m&4 and p+f+following<=entries)
        output.append(r)
    if sparse is not None and sparse.get("statistics") is not None:
        stats=sparse["statistics"]
        expected=(sum(bool(m&2) for m in modes[1:]),sum(bool(m&1) for m in modes[1:]),
                  sum(bool(m&16) for m in modes[1:]),
                  min(2**64-1,sum(r["push_edges"] for r in output)),
                  min(2**64-1,sum(r["pull_neutral"] for r in output)))
        if (stats[0],stats[1],stats[2],stats[4],stats[5])!=expected:fail()
        for key,mask in (("mixed_layers",3),("snapshot_layers",4),("chunk_snapshot_layers",8)):
            if key in sparse and sparse[key]!=sum((m&mask)==mask for m in modes[1:]):fail()
    return output
