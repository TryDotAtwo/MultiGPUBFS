"""Reference for lossless sparse push in a ternary resident arena.

The previous list is the exclusion witness. Overflow of the next list
must not undo an exact arena update or discard a discovered vertex.
"""
from dataclasses import dataclass

@dataclass
class SparseStats:
    push_layers:int=0
    pull_layers:int=0
    rebuilt_lists:int=0
    overflow_layers:int=0
    push_edges:int=0
    pull_neutral:int=0

def sparse_ternary_layers(neighbors,root,capacity,*,degrees=None):
    if not 0<=root<len(neighbors) or capacity<0:raise ValueError("bad domain or capacity")
    n=len(neighbors)
    if any(u not in neighbors[v] for u,adj in enumerate(neighbors) for v in adj):
        raise ValueError("inverse closure required")
    # Circular lists: previous, current and a possibly partial next.
    ring=[None]*capacity;head=0;prev_count=0;cur_count=1
    valid=capacity>=1
    if valid:ring[0]=root
    bits=[0]*n;bits[root]=1
    color=1;out=[{root}];seen={root};stats=SparseStats()
    degree=degrees if degrees is not None else max(map(len,neighbors),default=0)
    def at(offset):return ring[(head+offset)%capacity]
    while True:
        previous=3-color
        neutral=n-prev_count-cur_count
        # For the actual permutation alphabet, push's rank evaluations are
        # bounded by cur_count*degree and pull evaluates every neutral state.
        # This is a work-count screen, not a measured speed guarantee.
        useful=degree>0 and cur_count*degree<neutral
        if not valid and useful and prev_count+cur_count<=capacity:
            previous_ids=[v for v,x in enumerate(bits) if x==previous]
            current_ids=[v for v,x in enumerate(bits) if x==color]
            assert len(previous_ids)==prev_count and len(current_ids)==cur_count
            ring[:prev_count+cur_count]=previous_ids+current_ids
            head=0;valid=True;stats.rebuilt_lists+=1
        if valid and useful:
            next_count=0
            tail=prev_count+cur_count
            free=capacity-tail
            # Old previous remains a blocker throughout the entire push.
            for i in range(cur_count):
                v=at(prev_count+i)
                assert bits[v]==color
                for u in neighbors[v]:
                    stats.push_edges+=1
                    if bits[u]:continue
                    bits[u]=previous
                    if next_count<free:ring[(head+tail+next_count)%capacity]=u
                    next_count+=1
            # Clear only exact previous IDs after generation. New digits
            # of the same colour are not in this list.
            for i in range(prev_count):
                v=at(i);assert bits[v]==previous;bits[v]=0
            head=(head+prev_count)%capacity
            valid=next_count<=free
            stats.push_layers+=1
            if not valid:stats.overflow_layers+=1
        else:
            next_count=0
            # Current predicate cannot change, so arbitrary update order is safe.
            for v in range(n):
                if bits[v]==color:continue
                if bits[v]==previous:bits[v]=0
                else:
                    stats.pull_neutral+=1
                    if any(bits[u]==color for u in neighbors[v]):
                        bits[v]=previous;next_count+=1
            valid=False;stats.pull_layers+=1
        next_set={v for v,c in enumerate(bits) if c==previous}
        assert next_count==len(next_set)
        if not next_count:return out,stats
        assert not seen&next_set
        seen|=next_set;out.append(next_set)
        prev_count,cur_count=cur_count,next_count;color=previous

def replay_full_domain_counts(domain,counts,degree,capacity):
    """Exact mode/work-count replay for a previously known complete orbit.

    This does not predict CUDA seconds, contention, memory traffic,
    or future layer sizes. It is not consulted by automatic selection.
    """
    if (not counts or counts[0]!=1 or any(type(c) is not int or c<=0 for c in counts)
            or sum(counts)!=domain or degree<=0 or capacity<0):
        raise ValueError("complete exact domain required")
    stats=SparseStats();valid=capacity>=1;prev=0;baseline=0
    for i,cur in enumerate(counts[:-1]):
        following=counts[i+1];neutral=domain-prev-cur
        baseline+=neutral
        useful=neutral>0 and cur<=(neutral-1)//degree
        if not valid and useful and prev+cur<=capacity:
            valid=True;stats.rebuilt_lists+=1
        if valid and useful:
            stats.push_layers+=1;stats.push_edges+=cur*degree
            valid=prev+cur+following<=capacity
            if not valid:stats.overflow_layers+=1
        else:
            stats.pull_layers+=1;stats.pull_neutral+=neutral;valid=False
        prev=cur
    return stats,baseline

def sparse_ternary_owned_layers(neighbors,root,owner,capacities,*,degree):
    """Independent owner-distributed model; owner mapping is arbitrary."""
    n=len(neighbors);world=len(capacities)
    if (len(owner)!=n or not 0<=root<n or not world or any(c<0 for c in capacities)
            or any(not 0<=r<world for r in owner) or degree<=0
            or any(u not in neighbors[v] for u,adj in enumerate(neighbors) for v in adj)):
        raise ValueError("invalid owned domain")
    ring=[[None]*cap for cap in capacities];heads=[0]*world
    previous_count=[0]*world;current_count=[0]*world;current_count[owner[root]]=1
    valid=capacities[owner[root]]>0
    if valid:ring[owner[root]][0]=root
    colors=[0]*n;colors[root]=1;color=1;layers=[{root}];seen={root};stats=SparseStats()
    while True:
        old_previous=3-color;following=[0]*world
        neutral=n-sum(previous_count)-sum(current_count)
        useful=degree*sum(current_count)<neutral
        if not valid and useful and all(p+c<=cap for p,c,cap in zip(previous_count,current_count,capacities)):
            for r in range(world):
                ids=[v for v,x in enumerate(colors) if owner[v]==r and x==old_previous]
                current=[v for v,x in enumerate(colors) if owner[v]==r and x==color]
                assert len(ids)==previous_count[r] and len(current)==current_count[r]
                ring[r][:len(ids)+len(current)]=ids+current
                heads[r]=0
            valid=True;stats.rebuilt_lists+=1
        if valid and useful:
            # Source ownership and target ownership need not agree.
            # The target's next insertion must never overwrite its old lists.
            for r in range(world):
                for i in range(current_count[r]):
                    v=ring[r][(heads[r]+previous_count[r]+i)%capacities[r]]
                    assert owner[v]==r and colors[v]==color
                    for u in neighbors[v]:
                        stats.push_edges+=1
                        if colors[u]:continue
                        colors[u]=old_previous
                        dst=owner[u];used=previous_count[dst]+current_count[dst]
                        if following[dst]<capacities[dst]-used:
                            ring[dst][(heads[dst]+used+following[dst])%capacities[dst]]=u
                        following[dst]+=1
            for r in range(world):
                for i in range(previous_count[r]):
                    v=ring[r][(heads[r]+i)%capacities[r]]
                    assert owner[v]==r and colors[v]==old_previous
                    colors[v]=0
                if capacities[r]:heads[r]=(heads[r]+previous_count[r])%capacities[r]
            valid=all(p+c+f<=cap for p,c,f,cap in zip(previous_count,current_count,following,capacities))
            stats.push_layers+=1
            if not valid:stats.overflow_layers+=1
        else:
            for v in range(n):
                if colors[v]==color:continue
                if colors[v]==old_previous:colors[v]=0
                else:
                    stats.pull_neutral+=1
                    if any(colors[u]==color for u in neighbors[v]):
                        colors[v]=old_previous;following[owner[v]]+=1
            valid=False;stats.pull_layers+=1
        next_set={v for v,x in enumerate(colors) if x==old_previous}
        actual=[0]*world
        for v in next_set:actual[owner[v]]+=1
        assert actual==following
        if not next_set:return layers,stats
        assert not next_set&seen
        seen|=next_set;layers.append(next_set)
        previous_count,current_count=current_count,following;color=old_previous

def sparse_ternary_mixed_layers(neighbors,root,owner,capacities,*,degree):
    """Owner-local push/pull and independent list validity reference.

    Ring content is modeled as disjoint immutable previous/current and
    bounded next lists; scan-only source membership is read from colors.
    """
    n=len(neighbors);world=len(capacities)
    if (len(owner)!=n or not 0<=root<n or not world or any(c<0 for c in capacities)
            or any(not 0<=r<world for r in owner) or degree<=0
            or any(u not in neighbors[v] for u,adj in enumerate(neighbors) for v in adj)):
        raise ValueError("invalid owned domain")
    owners=[[v for v,r in enumerate(owner) if r==i] for i in range(world)]
    colors=[0]*n;colors[root]=1;color=1
    prev=[0]*world;cur=[0]*world;cur[owner[root]]=1
    previous_lists=[[] for _ in range(world)];current_lists=[[] for _ in range(world)]
    valid=[cur[r]<=capacities[r] for r in range(world)]
    if valid[owner[root]]:current_lists[owner[root]]=[root]
    out=[{root}];seen={root};stats=SparseStats()
    mixed=scan_sources=0
    while True:
        previous=3-color;following=[0]*world
        neutral=[len(owners[r])-prev[r]-cur[r] for r in range(world)]
        eligible={r for r in range(world) if owners[r] and prev[r]+cur[r]<=capacities[r]}
        push=eligible if any(capacities) and degree*sum(cur)<sum(neutral[r] for r in eligible) else set()
        rebuilt=False
        for r in push:
            if not valid[r]:
                previous_lists[r]=[v for v in owners[r] if colors[v]==previous]
                current_lists[r]=[v for v in owners[r] if colors[v]==color]
                assert len(previous_lists[r])==prev[r] and len(current_lists[r])==cur[r]
                valid[r]=True;rebuilt=True
        stats.rebuilt_lists+=rebuilt
        new=[[] for _ in range(world)]
        if push:
            stats.push_layers+=1
            if any(owners[r] for r in range(world) if r not in push):mixed+=1
            for r in range(world):
                sources=current_lists[r] if valid[r] else [v for v in owners[r] if colors[v]==color]
                assert len(sources)==cur[r]
                scan_sources+=bool(cur[r] and not valid[r])
                for v in sources:
                    assert colors[v]==color
                    for u in neighbors[v]:
                        stats.push_edges+=1
                        dst=owner[u]
                        if dst not in push or colors[u]:continue
                        colors[u]=previous
                        if following[dst]<capacities[dst]-prev[dst]-cur[dst]:new[dst].append(u)
                        following[dst]+=1
            overflow=False
            for r in push:
                for v in previous_lists[r]:
                    assert colors[v]==previous
                    colors[v]=0
                valid[r]=following[r]<=capacities[r]-prev[r]-cur[r]
                overflow|=not valid[r]
            stats.overflow_layers+=overflow
        pull=[r for r in range(world) if owners[r] and r not in push]
        if pull:
            stats.pull_layers+=1
            for r in pull:
                for v in owners[r]:
                    if colors[v]==color:continue
                    if colors[v]==previous:colors[v]=0
                    else:
                        stats.pull_neutral+=1
                        if any(colors[u]==color for u in neighbors[v]):
                            colors[v]=previous;following[r]+=1
                valid[r]=not(cur[r] or following[r])
        next_set={v for v,c in enumerate(colors) if c==previous}
        actual=[0]*world
        for v in next_set:actual[owner[v]]+=1
        assert actual==following
        if not next_set:return out,stats,mixed,scan_sources
        assert not seen&next_set
        seen|=next_set;out.append(next_set)
        for r in range(world):
            if valid[r]:
                previous_lists[r]=current_lists[r] if cur[r] else []
                current_lists[r]=new[r]
        prev,cur=cur,following;color=previous
