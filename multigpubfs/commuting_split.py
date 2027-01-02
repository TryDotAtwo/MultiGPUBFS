"""Target-only exact split of any two cross-commuting label alphabets.

No exclusive factor or complete commutation is required. The reverse
alphabet must act bijectively on every certified local domain.
"""
from math import lcm,prod
from sys import getsizeof
from .structural_storage import ProofProgress,ProofUnavailable


def _order(move,storage):
    check=storage.check
    order=1
    for m in move:
        storage.fits(len(m)+getsizeof(bytearray()))
        seen=bytearray(len(m))
        for i in range(len(m)):
            check()
            if seen[i]:continue
            j=i;n=0
            while not seen[j]:
                check();seen[j]=1;j=m[j];n+=1
            order=lcm(order,n)
    return order


def _split(rows,moves,groups,reversible,targets,storage):
    check=storage.check
    domain=prod(map(len,rows))
    items=[]
    for group in groups:
        check()
        rev=all(reversible[g] for g in group)
        # The cardinality of a subgroup-restricted orbit is bounded by
        # its active domains. For a singleton bijection use its exact
        # order as well, valid for every target, not just the root.
        active=tuple(f for f,r in enumerate(rows)
                     if any(moves[g][f]!=tuple(range(len(r))) for g in group))
        bound=prod(len(rows[f]) for f in active)
        if len(group)==1 and rev:bound=min(bound,_order(moves[group[0]],storage))
        items.append((tuple(group),rev,bound))
    # Cross-commuting components can be assigned to either alphabet.
    # Noninvertible ones necessarily stay forward. Greedy balances
    # certified cardinality upper bounds, not a claim of optimal split.
    left=[];right=[];a=1;b=1
    for group,rev,w in items:
        if not rev:left.extend(group);a=min(domain,a*w)
    remaining=sorted((x for x in items if x[1]),key=lambda x:(-x[2],x[0]))
    nt=max(1,targets)
    for i,(group,_,w) in enumerate(remaining):
        check()
        put_a=min(domain,a*w)+min(domain,nt*b)
        put_b=a+min(domain,nt*b*w)
        if not right and i==len(remaining)-1:
            side=False
        elif not left and i==len(remaining)-1:
            side=True
        else:
            side=put_a<=put_b
        if side:left.extend(group);a=min(domain,a*w)
        else:right.extend(group);b=min(domain,b*w)
    if not left or not right:
        raise ProofUnavailable("COMMUTING_SPLIT_NO_TWO_ALPHABETS")
    return tuple(sorted(left)),tuple(sorted(right)),a,min(domain,nt*b)


def split_nearest(rows,moves,labels,groups,reversible,eligible,storage,*,capture=None):
    check=storage.check
    if not eligible:return None,{"commuting_split_left_states":0,"commuting_split_right_states":0}
    targets={}
    for i,t,codes in eligible:
        check()
        if codes not in targets or i<targets[codes][0]:
            targets[codes]=i,t
    A,B,upper_a,upper_b=_split(rows,moves,groups,reversible,len(targets),storage)
    inverse={}
    for g in B:
        check()
        local=[]
        for m in moves[g]:
            check()
            inv=[None]*len(m)
            for x,y in enumerate(m):
                check()
                if inv[y] is not None:raise RuntimeError("COMMUTING_SPLIT_INVERSE")
                inv[y]=x
            if any(x is None for x in inv):raise RuntimeError("COMMUTING_SPLIT_INVERSE")
            storage.retain(storage.tuple_bytes(len(inv)))
            local.append(tuple(inv))
        inverse[g]=tuple(local)
    if capture is not None:capture.update(A=A,B=B,inverse=inverse)
    root=(0,)*len(rows)
    # Left: shortest A word from root. Right: shortest B word to any
    # target, with ties ordered by original target index. Cross
    # commutation permits every global word to be rearranged A then B.
    L={root:(0,None,None)}
    R={codes:(0,i,None,None) for codes,(i,_) in targets.items()}
    by_index={i:t for i,t in targets.values()}
    storage.retain(getsizeof(targets)+getsizeof(by_index)+getsizeof(root)+getsizeof(L[root])
                   +getsizeof(L)+getsizeof(R))
    left=[root];right=sorted(R,key=lambda x:R[x][1])
    dl=dr=0;best=None
    transitions=0
    min_left=min_right=None
    def meet(x):
        nonlocal best,min_left,min_right
        if x in L and x in R:
            a,b=L[x][0],R[x][0]
            min_left=a if min_left is None else min(min_left,a)
            min_right=b if min_right is None else min(min_right,b)
            candidate=(a+b,R[x][1],x)
            if best is None or candidate[:2]<best[:2]:best=candidate
    meet(root)
    progress=ProofProgress(check)
    for x in R:
        storage.retain(getsizeof(x)+getsizeof(R[x])+4*storage.pointer)
    storage.refresh()
    while True:
        check()
        # Both alphabets are unit-cost. Once each side is closed or has
        # visited every word through the witness length, any unknown
        # meeting costs strictly more. The tie by target ID is exact.
        can_l=bool(left) and (best is None or dl<best[0])
        can_r=bool(right) and (best is None or dr<best[0])
        if not can_l and not can_r:break
        forward=can_l and (not can_r or len(left)*len(A)<=len(right)*len(B))
        frontier,table,gs,depth=(left,L,A,dl) if forward else (right,R,B,dr)
        after=[]
        for k,x in enumerate(frontier):
            check()
            for g in gs:
                check()
                move=moves[g] if forward else inverse[g]
                y=tuple(m[v] for m,v in zip(move,x));transitions+=1
                if y in table:continue
                storage.retain(getsizeof(y)+storage.tuple_bytes(3 if forward else 4)+4*storage.pointer)
                if forward:table[y]=(depth+1,x,g)
                else:table[y]=(depth+1,table[x][1],x,g)
                after.append(y);meet(y)
            progress.advance(len(gs),(len(frontier)-k-1)*len(gs))
        # Right frontier generation starts in increasing origin order;
        # first arrival at a depth is therefore the smallest origin ID.
        if not forward:after.sort(key=lambda x:R[x][1])
        storage.refresh()
        if forward:left=after;dl+=1
        else:right=after;dr+=1
    info=dict(commuting_split_left_labels=len(A),commuting_split_right_labels=len(B),
              commuting_split_left_upper=upper_a,commuting_split_right_upper=upper_b,
              commuting_split_left_states=len(L),commuting_split_right_states=len(R),
              commuting_split_transitions=transitions)
    if best is None:return None,info
    if capture is not None:
        # To bound one length, the OTHER orbit must be completely
        # closed. Any as-yet undiscovered state on this side has
        # larger distance than every observed meeting on this side.
        # An incomplete opposite orbit certifies no such bound.
        capture["minimum_A"]=min_left if not right else 0
        capture["minimum_B"]=min_right if not left else 0
        capture["A_closed"]=not left
        capture["B_closed"]=not right
    distance,idx,x=best
    storage.fits(2*storage.tuple_bytes(distance))
    a=[];y=x
    while L[y][1] is not None:
        check();_,y,g=L[y];a.append(labels[g])
    b=[];y=x
    while R[y][2] is not None:
        check();_,_,y,g=R[y];b.append(labels[g])
    word=tuple(reversed(a))+tuple(b)
    if len(word)!=distance or R[y][1]!=idx:
        raise RuntimeError("COMMUTING_SPLIT_WITNESS")
    return (distance,idx,by_index[idx],word),info
