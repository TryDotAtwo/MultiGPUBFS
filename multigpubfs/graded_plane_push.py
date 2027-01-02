"""Exact optional one-grade snapshot/forward lease and observed receipt."""
from math import factorial
from collections import Counter


def lease(plan,inventory,metadata_bytes,forward_bytes,context_guard):
    if type(metadata_bytes) is not int or metadata_bytes<=0:return {}
    ends=plan["owner_word_ends"];world=len(ends)
    words=[b-a for a,b in zip((0,*ends),ends)]
    active=sum(bool(w) for w in words)
    core=[(metadata_bytes*world if active>1 else 0)+forward_bytes if w else 0 for w in words]
    head=[row.get("additional_reserve_bytes",0)+context_guard if w else 0
          for w,row in zip(words,inventory)]
    slack=[max(0,row["free_bytes"]-row.get("additional_reserve_bytes",0)-guard)
           for row,guard in zip(inventory,plan["guarded_bytes"])]
    if any(c>s for c,s in zip(core,slack)):return {}
    snapshot=[4*w for w in words]
    if any(c+b>s for c,b,s in zip(core,snapshot,slack)):snapshot=[0]*world
    return dict(graded_push_metadata_bytes=metadata_bytes,graded_push_core=core,
                graded_push_snapshot=snapshot,graded_push_headroom=head)


def validate_receipt(request,actual_core,actual_snapshot,flags,statistics,layers,modes,status,states,bounded):
    def fail():raise RuntimeError("GRADED_PUSH_RECEIPT")
    expected_core=request["graded_push_core"];expected_snapshot=request["graded_push_snapshot"];world=len(expected_core)
    if (type(flags) is not int or flags not in (0,1,3) or len(actual_core)!=world or len(actual_snapshot)!=world
            or any(type(v) is not int or v<0 for v in [*actual_core,*actual_snapshot])
            or actual_core!=(expected_core if flags&1 else [0]*world)
            or actual_snapshot!=(expected_snapshot if flags&2 else [0]*world)
            or flags&2 and not any(expected_snapshot)
            or bounded and flags):
        fail()
    if statistics is None:
        if flags or any(m&2 for m in modes or []):fail()
    else:
        if (not isinstance(statistics,list) or len(statistics)!=8 or any(type(v) is not int or not 0<=v<2**64 for v in statistics)
                or modes is None or len(modes)!=len(layers) or not layers or modes[0]!=0):
            fail()
        affine=request.get("graded_affine")
        m=request["affine_period"] if affine else 2
        domain=request.get("rank_domain")
        if domain is None:domain=factorial(request["n"])
        size=domain//m;words=(size+31)//32
        labels=len(request["rotation_moves"]) if affine else len({tuple(row) for row in request["rotation_moves"]
                       if any(j!=v for j,v in enumerate(row))})
        terminal=statistics[7]
        if terminal not in (0,1,2) or bool(terminal)!=(status==0 and states<domain):fail()
        expected=[0]*7
        for i,mode in enumerate([*modes[1:],*([terminal] if terminal else [])],1):
            p=layers[i-m] if i>=m else 0;f=layers[i-1];neutral=size-p
            if neutral<0:fail()
            if mode==2:
                if not flags&1 or p and not flags&2 or labels*f>=neutral:fail()
                expected[1 if p else 0]+=1;expected[3]+=labels*f
                if p:expected[5]+=words
                expected[6]+=words
            elif mode==1:
                expected[2]+=1;expected[4]+=neutral
            else:fail()
        if [min(2**64-1,v) for v in expected]!=statistics[:7]:fail()
    return dict(requested_core_bytes_by_rank=list(expected_core),requested_snapshot_bytes_by_rank=list(expected_snapshot),
                actual_core_bytes_by_rank=list(actual_core),actual_snapshot_bytes_by_rank=list(actual_snapshot),
                core_admitted=bool(flags&1),snapshot_admitted=bool(flags&2),statistics=statistics)

def reference_layers(neighbors,grades,root,period,*,snapshot,degree,source_order=None):
    """Independent exact old-target bitset model for testing graph semantics."""
    n=len(neighbors)
    if period<2 or not 0<=root<n or grades[root]!=0 or len(grades)!=n or degree<=0:return None
    if any(grades[v]!=(grades[u]+1)%period for u,adj in enumerate(neighbors) for v in adj):
        raise ValueError("grade violation")
    incoming=[[] for _ in range(n)]
    for u,adj in enumerate(neighbors):
        for v in adj:incoming[v].append(u)
    classes=[[v for v in range(n) if grades[v]==g] for g in range(period)]
    planes=[set() for _ in range(period)];planes[0]={root}
    out=[{root}];seen={root};color=0;counts=[0,0,0]
    while True:
        target=(color+1)%period;old=set(planes[target]);current=planes[color]
        neutral=len(classes[target])-len(old)
        if (not old or snapshot) and degree*len(current)<neutral:
            new=set() # zero target only after old membership is retained
            sources=list(current)
            if source_order is not None:sources=source_order(sources)
            for v in sources:
                for u in neighbors[v]:
                    if u not in old:new.add(u)
            counts[1 if old else 0]+=1
        else:
            new={v for v in classes[target] if v not in old and any(u in current for u in incoming[v])}
            counts[2]+=1
        if not new:return out,counts
        assert not seen&new
        planes[target]=new;seen|=new;out.append(new);color=target
