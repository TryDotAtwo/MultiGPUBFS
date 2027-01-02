"""Exact staged predecessor pull for capacity-constrained peer islands.

A future physical arm can carry a source strip through host staging and
accumulate the existential predecessor predicate on a target tile.
This module proves the admission geometry and supplies an independent
reference; it is not a claim of CUDA support or speed.
"""
from dataclasses import dataclass
from time import monotonic


def ceildiv(a,b):
    return (a+b-1)//b


@dataclass(frozen=True)
class TilePlan:
    target_words: int
    staging_words: int
    target_tiles: int
    remote_strips: int
    device_transfer_bytes: int
    target_word_visits: int
    kernel_launches: int


def staged_candidates(local_words,remote_words,device_slack_words,host_staging_words,*,deadline):
    """A Pareto menu of exact work/traffic bounds, within the proof lease.

    One uint32 per target word stores provisional discovery flags; the
    other scratch array stores a contiguous source strip. The local
    immutable source owner can be read directly. The host buffer is reused.
    Device transfer counts BOTH D2H and H2D bytes, including each target
    tile replay; visits count one local scan, one per strip, and commit.
    """
    remote_words=tuple(remote_words)
    if (type(local_words) is not int or local_words<1 or
        any(type(w) is not int or w<0 for w in remote_words) or
        type(device_slack_words) is not int or type(host_staging_words) is not int):
        raise ValueError("STAGED_GEOMETRY")
    remote=tuple(w for w in remote_words if w)
    if not remote or device_slack_words<2 or host_staging_words<1:return ()
    largest=min(local_words,device_slack_words-1)
    transferred_words=sum(remote);largest_source=max(remote)
    offered=[]
    t=1
    while t<=largest:
        if deadline is not None and monotonic()>=deadline:break
        tiles=ceildiv(local_words,t)
        # At a fixed tile count the smallest target allocation maximizes
        # strip size, hence minimizes strip launches and scans.
        b=min(largest_source,host_staging_words,device_slack_words-t)
        if b<1:break
        strips=sum(ceildiv(w,b) for w in remote)
        offered.append(TilePlan(t,b,tiles,strips,8*transferred_words*tiles,
                                local_words*(strips+2),tiles*(strips+2)))
        # floor((local_words-1)/t) is constant through this breakpoint.
        q=(local_words-1)//t
        if not q:break
        t=(local_words-1)//q+1
        # An unbounded quotient enumeration is not purchased absent a
        # deadline; the extreme full-target candidate remains available.
        if deadline is None:break
    if largest>1 and (deadline is None or monotonic()<deadline):
        t=largest;b=min(largest_source,host_staging_words,device_slack_words-t)
        if b:
            tiles=ceildiv(local_words,t);strips=sum(ceildiv(w,b) for w in remote)
            offered.append(TilePlan(t,b,tiles,strips,8*transferred_words*tiles,
                                    local_words*(strips+2),tiles*(strips+2)))
    # As t increases, tile count is nonincreasing and strip count
    # nondecreasing. Distinct counts trade traffic against visits; equal
    # tile counts prefer fewer strips, equal strip counts prefer fewer
    # tiles (both also minimize launches). Linear frontier extraction.
    frontier=[]
    for p in offered:
        if frontier and frontier[-1].target_tiles==p.target_tiles:continue
        if frontier and frontier[-1].remote_strips==p.remote_strips:frontier.pop()
        frontier.append(p)
    return tuple(frontier)


def staged_step(incoming,source_words,target_words,source_slot,target_slot,slots,source_strip,target_tile):
    """Reference exact tile commit with radix-independent ordinal digits.

    incoming[v] is the predecessor ordinal set in the immutable source
    grade. A zero target digit is eligible; any nonzero digit blocks a
    rediscovery, including the old reused slot. A strip contributes an
    OR only; retirement occurs after every strip has been examined.
    """
    if slots<1 or source_strip<1 or target_tile<1 or not source_slot or not target_slot:
        raise ValueError("STAGED_STEP_GEOMETRY")
    if len(incoming)!=len(target_words) or any(
        any(not 0<=u<len(source_words) for u in row) for row in incoming):
        raise ValueError("STAGED_PREDECESSOR_RANGE")
    out=list(target_words)
    discovered=0
    for t in range(0,len(target_words),slots*target_tile):
        end=min(len(target_words),t+slots*target_tile)
        old=target_words[t:end]
        next_flags=[False]*len(old)
        for s in range(0,len(source_words),slots*source_strip):
            stop=min(len(source_words),s+slots*source_strip)
            for j,digit in enumerate(old):
                if not digit and not next_flags[j]:
                    next_flags[j]=any(s<=u<stop and source_words[u]==source_slot for u in incoming[t+j])
        for j,digit in enumerate(old):
            if next_flags[j]:out[t+j]=target_slot;discovered+=1
            elif digit==target_slot:out[t+j]=0
    return out,discovered
