"""Exact optional one-grade snapshot/forward lease and observed receipt."""
from math import factorial
from collections import Counter


def lease(plan,inventory,metadata_bytes,forward_bytes,context_guard,compact_metadata_bytes=0):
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
    result=dict(graded_push_metadata_bytes=metadata_bytes,graded_push_core=core,
                graded_push_snapshot=snapshot,graded_push_headroom=head)
    if compact_metadata_bytes==metadata_bytes:
        auxiliary=[]
        for w,c,s in zip(words,core,slack):
            full=4*w;usable=min(full,max(0,s-c))//4*4
            auxiliary.append(usable if usable==full or usable>=20 else 0)
        result.update(graded_push_compact_metadata_bytes=metadata_bytes,graded_push_auxiliary=auxiliary)
    return result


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

def compact_geometry_bytes(domain,count):
    """Smallest aligned Elias–Fano payload plus two prefix boundaries."""
    if count==0:return 0
    if not 0<count<=domain:return None
    result=None
    for low in range(64):
        if count*low>=2**64 or (domain>>low)+count>=2**64:continue
        payload=4*((count*low+31)//32+((domain>>low)+count+31)//32)+16
        if result is None or payload<result:result=payload
    return result


def validate_compact_receipt(request,actual_core,actual_aux,flags,rows,layers,modes,status,states,bounded,terminal_mode,
                             *,empirical_push_layers=()):
    def fail():raise RuntimeError("GRADED_COMPACT_PUSH_RECEIPT")
    core=request["graded_push_core"];aux=request["graded_push_auxiliary"];world=len(core)
    if (type(flags) is not int or flags not in (0,1) or actual_core!=(core if flags else [0]*world) or len(actual_aux)!=world
            or any(type(a) is not int or not 0<=a<=b or a%4 for a,b in zip(actual_aux,aux))
            or any(actual_aux) and not flags or bounded and flags):
        fail()
    period=request.get("lifted_period",request.get("affine_period",2));domain=request["rank_domain"];size=domain//period
    ends=request["owner_word_ends"];words=[b-a for a,b in zip((0,*ends),ends)]
    history=request.get("rolling_history",1);slots=request.get("rolling_slots",32)
    sizes=[max(0,min(size,slots*b)-slots*a) for a,b in zip((0,*ends),ends)]
    if any(a>4*w or a!=4*w and 0<a<20 for a,w in zip(actual_aux,words)):fail()
    terminal=status==0 and states<domain
    if (bool(terminal_mode)!=terminal or len(rows)!=(len(layers)+terminal)*world*4 or len(modes)!=len(layers)
            or any(type(v) is not int or not 0<=v<2**64 for v in rows)):fail()
    records=[]
    for i in range(len(layers)+terminal):
        records.append([rows[(i*world+r)*4:(i*world+r+1)*4] for r in range(world)])
    root=next(i for i,w in enumerate(words) if w)
    if records[0]!=[[0,0,0,int(i==root)] for i in range(world)] or modes[0]!=0:fail()
    labels=request["lifted_labels"] if request.get("lifted_tuple_grade") else len(request["rotation_moves"]) if request.get("graded_affine") else len({tuple(row) for row in request["rotation_moves"]
                   if any(i!=v for i,v in enumerate(row))})
    stats=dict(zero_old_push_owner_layers=0,full_snapshot_push_owner_layers=0,compressed_push_owner_layers=0,
               one_pass_compressed_owner_layers=0,pull_owner_layers=0,mixed_layers=0,push_layers=0,pull_layers=0,
               push_edges=0,pull_neutral=0,copied_old_words=0,source_scan_words=0,compressed_prepare_words=0,
               compressed_clear_old=0,full_retire_scan_words=0,full_retire_old=0)
    for i,record in enumerate(records[1:],1):
        expected=layers[i] if i<len(layers) else 0
        if sum(r[3] for r in record)!=expected:fail()
        push_neutral=0;mode_bits=0
        for r,(mode,p,f,g) in enumerate(record):
            old=sum(records[i-j*period][r][3] for j in range(1,min(history,i//period)+1))
            reused=records[i-history*period][r][3] if i>=history*period else 0
            cur=records[i-1][r][3];c=sizes[r];w=words[r]
            if p!=old or f!=cur or not 0<=g<=c-p or p>c or f>c:fail()
            if not w:
                if mode or p or f or g:fail()
                continue
            if mode==1:
                stats["pull_owner_layers"]+=1;stats["pull_neutral"]+=c-p;mode_bits|=1
            elif mode in (2,3,4,5):
                if not flags:fail()
                mode_bits|=2;push_neutral+=c-p
                if mode==2:
                    if reused:fail()
                    stats["zero_old_push_owner_layers"]+=1
                elif mode==3:
                    if not reused or actual_aux[r]!=4*w:fail()
                    stats["full_snapshot_push_owner_layers"]+=1;stats["copied_old_words"]+=w
                    if history>1:
                        stats["full_retire_scan_words"]+=w;stats["full_retire_old"]+=reused
                else:
                    bound=compact_geometry_bytes(c,reused)
                    if not reused or not actual_aux[r] or actual_aux[r]>=4*w or bound is None or bound>actual_aux[r]:fail()
                    stats["compressed_push_owner_layers"]+=1
                    stats["compressed_clear_old"]+=reused;stats["compressed_prepare_words"]+=w*(2 if mode==4 else 1)
                    mode_bits|=4
                    if mode==5:
                        if bound+16>actual_aux[r]:fail()
                        stats["one_pass_compressed_owner_layers"]+=1;mode_bits|=8
            else:fail()
        f_total=layers[i-1]
        if mode_bits&2:
            if not labels:fail()
            logical=labels*f_total<push_neutral
            if not logical and (i not in empirical_push_layers or history<=1 or sum(bool(w) for w in words)!=1
                                or mode_bits!=2 or not push_neutral):fail()
            if logical and i in empirical_push_layers:fail()
            stats["push_layers"]+=1;stats["push_edges"]+=labels*f_total
            stats["source_scan_words"]+=sum(w for w,r in zip(words,record) if r[2])
        if i in empirical_push_layers and mode_bits!=2:fail()
        if mode_bits&1:stats["pull_layers"]+=1
        if mode_bits&3==3:stats["mixed_layers"]+=1
        if mode_bits!=(modes[i] if i<len(layers) else terminal_mode):fail()
    return dict(requested_core_bytes_by_rank=list(core),requested_snapshot_bytes_by_rank=list(request["graded_push_snapshot"]),
                requested_auxiliary_bytes_by_rank=list(aux),actual_core_bytes_by_rank=list(actual_core),
                actual_snapshot_bytes_by_rank=[0]*world,actual_auxiliary_bytes_by_rank=list(actual_aux),
                core_admitted=bool(flags),snapshot_admitted=any(a==4*w and w for a,w in zip(actual_aux,words)),
                compact_push_admitted=any(0<a<4*w for a,w in zip(actual_aux,words)),
                statistics=None,compact_statistics=stats,owner_layer_rows=records,empty_terminal_mode=terminal_mode)

def reference_compact_layers(neighbors,grades,owners,root,period,auxiliary,degree):
    """Independent bitstream/owner model. No timing or native execution."""
    n=len(neighbors);world=len(auxiliary)
    if len(grades)!=n or len(owners)!=n or not 0<=root<n or grades[root]!=0:raise ValueError("graph")
    classes=[[[] for _ in range(world)] for _ in range(period)];incoming=[[] for _ in range(n)]
    for v in range(n):
        classes[grades[v]][owners[v]].append(v)
        for u in neighbors[v]:
            if grades[u]!=(grades[v]+1)%period:raise ValueError("grade")
            incoming[u].append(v)
    planes=[set() for _ in range(period)];planes[0]={root}
    out=[{root}];visited={root};color=0;stats=Counter()
    while True:
        target=(color+1)%period;current=planes[color]
        old=planes[target].copy();scope=classes[target];modes=[0]*world;payload={}
        neutral=0
        for r,vertices in enumerate(scope):
            if not vertices:continue
            p=sum(v in old for v in vertices);c=len(vertices);full=4*((c+31)//32)
            if p==0:mode=2
            elif auxiliary[r]>=full:mode=3
            else:
                bound=compact_geometry_bytes(c,p)
                mode=4 if bound is not None and bound<=auxiliary[r] else 1
            modes[r]=mode
            if mode>=2:neutral+=c-p
        if degree*len(current)>=neutral:modes=[1 if vertices else 0 for vertices in scope]
        if any(m>=2 for m in modes):
            # Encode old memberships as actual packed low and high
            # bitstreams, independent of the target's subsequent ORs.
            for r,vertices in enumerate(scope):
                if modes[r]==3:
                    payload[r]=old&set(vertices)
                    planes[target]-=payload[r]
                elif modes[r]==4:
                    ids=[i for i,v in enumerate(vertices) if v in old];c=len(vertices);p=len(ids)
                    low=min(range(64),key=lambda b:4*((p*b+31)//32+((c>>b)+p+31)//32))
                    lo=hi=0
                    for i,u in enumerate(ids):
                        lo|=(u&((1<<low)-1))<<(i*low);hi|=1<<((u>>low)+i)
                    payload[r]=(low,lo,hi)
            for v in current:
                for u in neighbors[v]:
                    r=owners[u]
                    if modes[r]<2 or (modes[r]==3 and u in payload[r]):continue
                    planes[target].add(u)
            for r,vertices in enumerate(scope):
                if modes[r]!=4:continue
                low,lo,hi=payload[r];ordinal=0;decoded=set()
                while hi:
                    pos=(hi&-hi).bit_length()-1;hi&=hi-1
                    u=((pos-ordinal)<<low)|((lo>>(ordinal*low))&((1<<low)-1))
                    decoded.add(vertices[u]);ordinal+=1
                assert decoded==old&set(vertices)
                planes[target]-=decoded
        for r,vertices in enumerate(scope):
            if modes[r]==1:
                planes[target]-=set(vertices)
                planes[target]|={v for v in vertices if v not in old and any(u in current for u in incoming[v])}
        next_set=planes[target].copy()
        stats.update(modes)
        if 1 in modes and any(m>=2 for m in modes):stats["mixed"]+=1
        if not next_set:return out,stats
        assert not next_set&visited
        visited|=next_set;out.append(next_set);color=target
