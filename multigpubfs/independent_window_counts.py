"""Exact labelled word counts for products with one component per label.

Local words interleave in binomially many ways independent of the
representation of each finite component. No inverse or uniform degree
assumption is required; identity label IDs form their own component.
"""
from math import comb
from sys import getsizeof,int_info

from .structural_storage import ProofStorage,optional_proof


@optional_proof
def count_independent_product_windows(plan,targets,maximum,check):
    """Optional length tables; never a substitute for the word streamer."""
    if maximum<0 or not targets:return None
    targets=tuple(t for t in targets if t[0]<=maximum)
    if not targets:return None
    if getattr(check,"remaining_seconds",None) is not None:return None
    storage=ProofStorage(check)
    initial=plan.window_start()
    labels=plan.moves_by_label
    alphabet=len(labels)
    if not alphabet:return None
    # A full literal state/length propagation is the comparison geometry.
    # This is an operation-count bound on an optional proposal, not a
    # runtime prediction or a claim that literal propagation is optimal.
    limit=plan.domain*(maximum+1)*alphabet
    work=0
    bits=1+maximum*alphabet.bit_length()+len(targets).bit_length()
    int_bytes=getsizeof(0)+((bits+int_info.bits_per_digit-1)//int_info.bits_per_digit)*int_info.sizeof_digit
    width=maximum+1
    row_bytes=storage.tuple_bytes(width)+width*int_bytes
    local_actions=[{} for _ in initial];loops=0
    for move in labels:
        check()
        if move is None:loops+=1;continue
        axis,action=move
        table=local_actions[axis]
        table[action]=1+table.get(action,0)
    tables=[]
    for axis,root in enumerate(initial):
        check()
        local_targets=set(t[3][axis] for t in targets)
        storage.refresh();storage.retain(len(local_targets)*(row_bytes+storage.pointer*4))
        histogram={t:[0]*width for t in local_targets}
        state_counts={root:1}
        for d in range(width):
            check();storage.refresh()
            for t,h in histogram.items():
                work+=1
                if work>=limit:return None
                h[d]=state_counts.get(t,0)
            if d==maximum:break
            child={}
            for state,count in state_counts.items():
                for action,aliases in local_actions[axis].items():
                    check();work+=1
                    if work>=limit:return None
                    y=plan.window_step(state,action)
                    if y not in child:
                        storage.retain(getsizeof(y)+int_bytes+storage.pointer*6)
                    child[y]=child.get(y,0)+aliases*count
            state_counts=child
        tables.append(histogram)
    storage.refresh();storage.fits(4*row_bytes)
    total=[0]*width
    for distance,_,_,local in targets:
        check();counts=[1]+[0]*maximum
        for table,x in zip(tables,local,strict=True):
            child=[0]*width
            for d,a in enumerate(table[x]):
                if not a:continue
                for k in range(width-d):
                    check();work+=1
                    if work>=limit:return None
                    b=counts[k]
                    if b:child[d+k]+=comb(d+k,d)*a*b
            counts=child
        if loops:
            child=[0]*width
            for d in range(width):
                check();a=loops**d
                for k in range(width-d):
                    check();work+=1
                    if work>=limit:return None
                    b=counts[k]
                    if b:child[d+k]+=comb(d+k,d)*a*b
            counts=child
        if any(counts[:distance]) or counts[distance]==0:
            raise RuntimeError("INDEPENDENT_WINDOW_COUNT_DISTANCE")
        for d,x in enumerate(counts):total[d]+=x
    return tuple(total),work
