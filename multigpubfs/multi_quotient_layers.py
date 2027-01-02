"""Recover commuting orbit components through quotients by other labels.

The quotient signatures need not be physical private coordinates.
They are exact local orbit-equivalence classes under every other
commutation component, even for noninvertible total maps.
"""
from collections import Counter
from math import prod
from sys import getsizeof
from .structural_storage import ProofUnavailable,ProofProgress


def _apply(move,state):return tuple(m[v] for m,v in zip(move,state))


class _Work:
    def __init__(self,limit):
        self.limit=limit;self.done=0
    def add(self,n=1):
        self.done+=n
        if self.done>self.limit:raise ProofUnavailable("COMPONENT_QUOTIENT_WORK_LEASE")


class _Rollback:
    def __init__(self,n,work,check):
        self.parent=list(range(n));self.size=[1]*n
        self.log=[];self.work=work;self.check=check

    def find(self,x):
        self.work.add()
        while self.parent[x]!=x:
            self.work.add();x=self.parent[x]
        return x

    def union(self,a,b):
        self.check();self.work.add()
        a=self.find(a);b=self.find(b)
        if a==b:return
        if self.size[a]<self.size[b]:a,b=b,a
        self.log.append((a,b,self.size[a]))
        self.parent[b]=a;self.size[a]+=self.size[b]

    def rollback(self,n):
        while len(self.log)>n:
            self.work.add()
            a,b,old=self.log.pop()
            self.parent[b]=b;self.size[a]=old


def _quotient_tables(rows,moves,groups,storage,work):
    """One rollback factor pass for all single-component exclusions.

    Edges occurring in >=2 alphabet classes are permanent (excluding
    one cannot remove them). A unique edge from class c participates
    only in sibling subtrees not containing c, O(log component count).
    """
    check=storage.check;C=len(groups)
    tables=[[] for _ in groups]
    registry={}
    unions=0;unique_edges=permanent_edges=0
    for f,rr in enumerate(rows):
        check();n=len(rr)
        edges={}
        for c,group in enumerate(groups):
            bit=1<<c
            for g in group:
                m=moves[g][f]
                for x,y in enumerate(m):
                    check();work.add()
                    if x==y:continue
                    edge=(x,y) if x<y else (y,x)
                    old=edges.get(edge)
                    if old is None:
                        storage.retain(getsizeof(edge)+getsizeof(bit)+3*storage.pointer)
                        edges[edge]=bit
                    else:
                        new=old|bit
                        storage.retain(max(0,getsizeof(new)-getsizeof(old)))
                        edges[edge]=new
        # Union-by-size forest and at most n-1 live rollback records.
        # Count parent/size arrays and their integer payload explicitly.
        storage.fits(3*storage.tuple_bytes(n)+2*n*getsizeof(n)
                     +n*(storage.tuple_bytes(3)+3*getsizeof(n)))
        dsu=_Rollback(n,work,check)
        storage.fits(len(edges)*(storage.tuple_bytes(2)+storage.pointer)+C*getsizeof([]))
        exclusive=[[] for _ in groups]
        for (x,y),mask in edges.items():
            check()
            if mask&(mask-1):
                dsu.union(x,y);unions+=1;permanent_edges+=1
            else:
                exclusive[mask.bit_length()-1].append((x,y))
                unique_edges+=1
        # Forget changes below this permanent forest; keep its actual
        # parents/sizes and never roll back the permanent edges.
        dsu.log.clear()
        def visit(lo,hi):
            nonlocal unions
            check()
            if hi-lo==1:
                roots={}
                values=[]
                for x in range(n):
                    check();q=dsu.find(x)
                    values.append(roots.setdefault(q,x))
                key=tuple(values)
                old=registry.get(key)
                if old is None:
                    storage.retain(getsizeof(key)+sum(map(getsizeof,key))+3*storage.pointer)
                    registry[key]=key;old=key
                storage.retain(storage.pointer);tables[lo].append(old)
                return
            mid=(lo+hi)//2
            mark=len(dsu.log)
            for c in range(mid,hi):
                for x,y in exclusive[c]:dsu.union(x,y);unions+=1
            visit(lo,mid);dsu.rollback(mark)
            for c in range(lo,mid):
                for x,y in exclusive[c]:dsu.union(x,y);unions+=1
            visit(mid,hi);dsu.rollback(mark)
        visit(0,C)
        storage.refresh()
    return tuple(tuple(t) for t in tables),dict(
        quotient_unique_edges=unique_edges,quotient_permanent_edges=permanent_edges,
        quotient_union_attempts=unions,quotient_distinct_tables=len(registry))


class _RecoveredOrbit:
    """One actual orbit BFS, optionally stopped at a signature collision.

    A failed component retains its exact partial physical frontier;
    a one-component residual can resume it without repeating edges.
    """
    def __init__(self,rows,moves,labels,tables,storage,work):
        self.moves=moves;self.labels=tuple(labels);self.storage=storage;self.work=work
        self.width=len(rows);self.tables=tables
        root=(0,)*self.width
        self.states=[root];self.index={root:0}
        self.distance=[0];self.parents=[None]
        self.signature_index={} if tables is None else {self.signature(root):0}
        self.next_parent=self.next_label=0
        self.applications=0;self.injective=tables is not None
        self.complete=False
        storage.retain(getsizeof(root)+getsizeof(self.states)+getsizeof(self.index)
                       +getsizeof(self.distance)+getsizeof(self.parents)+getsizeof(self.signature_index))

    def signature(self,state):
        self.work.add(self.width)
        return tuple(table[v] for table,v in zip(self.tables,state))

    def run(self,*,signature=True):
        storage=self.storage;check=storage.check
        progress=ProofProgress(check)
        while self.next_parent<len(self.states):
            i=self.next_parent
            while self.next_label<len(self.labels):
                check()
                g=self.labels[self.next_label];self.next_label+=1
                self.work.add(self.width);self.applications+=1
                y=_apply(self.moves[g],self.states[i])
                if y in self.index:continue
                j=len(self.states)
                storage.retain(getsizeof(y)+storage.tuple_bytes(2)+getsizeof(self.distance[i]+1)
                               +5*storage.pointer)
                self.index[y]=j;self.states.append(y)
                self.distance.append(self.distance[i]+1);self.parents.append((i,g))
                if signature and self.tables is not None:
                    key=self.signature(y)
                    prior=self.signature_index.get(key)
                    if prior is not None:
                        self.injective=False
                        self.signature_index.clear()
                        return False
                    storage.retain(getsizeof(key)+3*storage.pointer)
                    self.signature_index[key]=j
            self.next_parent+=1;self.next_label=0
            progress.advance(len(self.labels),(len(self.states)-self.next_parent)*len(self.labels))
        self.complete=True
        storage.refresh()
        return self.injective

    def word(self,index):
        out=[]
        while index:
            index,g=self.parents[index];out.append(g)
        return tuple(reversed(out))

    def layers(self,storage):
        result=[[] for _ in range(max(self.distance)+1)]
        for i,d in enumerate(self.distance):
            storage.check();self.work.add();storage.retain(storage.pointer)
            result[d].append(i)
        return tuple(tuple(v) for v in result)


class MultiQuotientLayers:
    central_labels=0
    label_applications=0
    separator_peak_factors=0
    separator_peak_domain=0
    separator_profile_entries=0
    core_states=0

    def __init__(self,rows,moves,orbits,layers,sizes,facts):
        self.rows=rows;self.moves=moves;self.orbits=orbits;self.layers=layers
        self.sizes=sizes;self.domain=sum(sizes);self.cross_orbit=facts
        self.profile_distance_upper_bound=len(sizes)-1
        self.profile_count=sum(map(len,layers))
        self.enumerated_states=sum(len(o.states) for o in orbits)
        self.component_count=len(orbits)
        self.component_states=self.enumerated_states
        self.component_applications=sum(o.applications for o in orbits)
        self.exponent_transitions=facts["convolution_products"]
        self.suffix=[0]*(len(orbits)+1)
        for i in range(len(orbits)-1,-1,-1):
            self.suffix[i]=self.suffix[i+1]+len(layers[i])-1

    def layer_sizes(self):return self.sizes

    def iter_layer_states(self,depth):
        if not 0<=depth<len(self.sizes):return
        def choices(i,left):
            lo=max(0,left-self.suffix[i+1])
            hi=min(left,len(self.layers[i])-1)
            for d in range(lo,hi+1):
                for j in self.layers[i][d]:
                    yield left-d,j
        stack=[choices(0,depth)];selected=[]
        while stack:
            item=next(stack[-1],None)
            if item is None:
                stack.pop()
                if selected:selected.pop()
                continue
            left,j=item
            if len(stack)==len(self.orbits):
                ids=selected+[j]
                base=max(range(len(ids)),key=lambda i:self.orbits[i].distance[ids[i]])
                state=self.orbits[base].states[ids[base]]
                for i,x in enumerate(ids):
                    if i==base:continue
                    for g in self.orbits[i].word(x):state=_apply(self.moves[g],state)
                yield tuple(v for f,x in enumerate(state) for v in self.rows[f][x])
            else:
                selected.append(j);stack.append(choices(len(stack),left))


def _probe_orbits(rows,moves,groups,storage,work):
    check=storage.check
    tables,facts=_quotient_tables(rows,moves,groups,storage,work)
    trials=[];accepted=[]
    for i,(group,quotient) in enumerate(zip(groups,tables)):
        check()
        orbit=_RecoveredOrbit(rows,moves,group,quotient,storage,work)
        if orbit.run():accepted.append(i)
        trials.append(orbit)
    return trials,accepted,tables,facts


def _recover(rows,moves,groups,storage,work,reversible,*,keep_signatures=False,probed=None):
    """Certify complete component orbits and optionally a joint residual.

    Keep signatures until any target decoding completes. Partial
    extraction requires bijective selected alphabets on actual maps.
    """
    check=storage.check
    trials,accepted,tables,facts=(probed if probed is not None else
                                  _probe_orbits(rows,moves,groups,storage,work))
    if not accepted:return None
    reversible_reads=0
    if len(accepted)!=len(groups):
        rev,reversible_reads=reversible()
        accepted=[i for i in accepted if all(rev[g] for g in groups[i])]
        if not accepted:return None
    residual=[i for i in range(len(groups)) if i not in accepted]
    chosen=[trials[i] for i in accepted]
    if not keep_signatures:
        for o in chosen:
            o.tables=None;o.signature_index.clear()
    if residual:
        for i in residual:
            trials[i].tables=None;trials[i].signature_index.clear()
        if len(residual)==1:
            rest=trials[residual[0]]
            if not rest.complete:rest.run(signature=False)
        else:
            labels=tuple(g for i in residual for g in groups[i])
            for i in residual:trials[i]=None
            storage.refresh()
            rest=_RecoveredOrbit(rows,moves,labels,None,storage,work)
            rest.run(signature=False)
        chosen.append(rest)
    facts.update(method="local_quotient_components",commutation_components=len(groups),
                 independent_components=len(accepted),residual_components=len(residual))
    return chosen,len(accepted),reversible_reads,facts


def compile_multi_quotient(rows,moves,groups,storage,prework,reversible):
    """Return (plan or None, actual new accounted work)."""
    check=storage.check;f=len(rows);g=len(moves)
    work=_Work(prod(map(len,rows))*g*f-prework)
    probed=_probe_orbits(rows,moves,groups,storage,work)
    if len(probed[1])!=len(groups):
        flags,reads=reversible()
        if not probed[1] and len(groups)>2 and all(flags):
            from .multi_offset_layers import compile_offset_profiles
            try:
                plan=compile_offset_profiles(rows,moves,probed,storage,work,prework,reads)
            except (ProofUnavailable,MemoryError):
                plan=None
            return plan,work.done
        # If no injective component can be cancelled, the previous
        # product extraction has no valid route. Recover exact future
        # action isomorphisms without any inverse assumption.
        if not all(flags) and not any(all(flags[g] for g in groups[i]) for i in probed[1]):
            from .multi_future_profiles import compile_future_profiles
            try:
                plan=compile_future_profiles(rows,moves,probed,storage,work,prework,reads)
            except (ProofUnavailable,MemoryError):
                plan=None
            return plan,work.done
    recovered=_recover(rows,moves,groups,storage,work,reversible,probed=probed)
    if recovered is None:return None,work.done
    chosen,_,reversible_reads,facts=recovered
    # More than one nontrivial product factor required for a gain.
    chosen=[o for o in chosen if len(o.states)>1]
    if len(chosen)<2:return None,work.done
    domain=prod(len(o.states) for o in chosen)
    direct=domain*g*f
    if prework+reversible_reads+work.done>=direct:return None,work.done
    layers=[o.layers(storage) for o in chosen]
    sizes=(1,);convolution=0;histograms=[]
    for local in layers:
        h=tuple(map(len,local));histograms.append(h)
        width=len(sizes)+len(h)-1
        storage.fits(2*storage.tuple_bytes(width)+width*getsizeof(domain))
        out=[0]*width
        comparisons=len(sizes)*len(h)
        work.add(comparisons);convolution+=comparisons
        for i,a in enumerate(sizes):
            check()
            for j,b in enumerate(h):out[i+j]+=a*b
        sizes=tuple(out)
    if sum(sizes)!=domain or sizes[0]!=1:
        raise RuntimeError("COMPONENT_QUOTIENT_HISTOGRAM")
    if prework+reversible_reads+work.done>=direct:return None,work.done
    # The archive decoder replays all but the longest representative
    # word in a unique product. Compute that exact work proxy without
    # enumerating a single product state.
    work.add(sum(map(len,histograms)))
    total_dist=sum(sum(i*c for i,c in enumerate(h))*(domain//sum(h)) for h in histograms)
    cum=[0]*len(histograms);max_sum=0
    for d in range(1,max(map(len,histograms))):
        check()
        for i,h in enumerate(histograms):
            work.add()
            if d-1<len(h):cum[i]+=h[d-1]
        max_sum+=domain-prod(cum)
    if prework+reversible_reads+work.done>=direct:return None,work.done
    # Only orbit states, shortest parent words and layer indices are
    # needed by the immutable archive plan. Release proof tables.
    for o in chosen:
        o.tables=None;o.signature_index.clear();o.index.clear()
    facts.update(component_orbits=[len(o.states) for o in chosen],
                 domain=domain,convolution_products=convolution,
                 accounted_candidate_geometry=prework+reversible_reads+work.done,
                 explicit_map_read_geometry=direct,
                 full_archive_replay_map_reads=(total_dist-max_sum)*f)
    return MultiQuotientLayers(rows,moves,chosen,layers,sizes,facts),work.done
