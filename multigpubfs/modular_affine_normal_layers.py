"""Exact full layer counts from joint relative macro-distance histograms."""
from collections import Counter,deque
from dataclasses import dataclass
from itertools import product
from math import prod
from sys import getsizeof

from .modular_affine_chart import compile_modular_affine_chart,identity_columns,apply,add,sub
from .modular_affine_normal_nearest import _advance,modular_shared_group_bound
from .modular_translation_metric import compile_modular_translation_metric
from .structural_storage import ProofStorage,ProofProgress,ProofUnavailable,optional_proof


def _partition(chart,check):
    r=len(chart.divisors);I=identity_columns(chart.divisors);parent=list(range(r))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):parent[root(i)]=root(j)
    for cols,bias in zip(chart.columns,chart.biases):
        check()
        for j,col in enumerate(cols):
            for i,v in enumerate(col):
                if i!=j and v:union(i,j)
        if cols==I:
            support=[i for i,v in enumerate(bias) if v]
            for i in support[1:]:union(i,support[0])
    groups={}
    for i in range(r):groups.setdefault(root(i),[]).append(i)
    return tuple(tuple(g) for g in groups.values())


def _macros(chart,bound,storage):
    q=chart.modulus;div=chart.divisors;I=identity_columns(div);zero=(0,)*len(div);check=storage.check
    pure=[];shared=set()
    for label,(cols,b,inv) in enumerate(zip(chart.columns,chart.biases,chart.inverses)):
        check()
        if cols==I:
            if any(b):pure.append((b,label))
        else:shared.add((inv,sub(zero,apply(inv,b,div,q),q)))
    if not pure or not shared:return None
    root=(I,zero,frozenset(v for v,_ in pure));depths={root:0};queue=deque([root])
    progress=ProofProgress(check)
    while queue:
        check();state=queue.popleft();h=depths[state]
        for inv in shared:
            check();child=_advance(state,inv,pure,div,q)
            if child in depths:continue
            cols,bias,available=child
            storage.retain(getsizeof(child)+getsizeof(cols)+getsizeof(available)+
                           sum(getsizeof(v)+len(v)*(storage.pointer+getsizeof(q))
                               for v in (*cols,*available))+6*storage.pointer)
            depths[child]=h+1;queue.append(child)
            if len(depths)>bound:raise RuntimeError("MODULAR_NORMAL_LAYER_MACRO_BOUND")
        progress.advance(len(shared),len(queue)*len(shared))
    return tuple((h,*state) for state,h in depths.items())


def _normalize(values):
    finite=[v for v in values if v is not None]
    if not finite:return None
    shift=min(finite)
    return tuple(None if v is None else v-shift for v in values),shift


def _join(a,b):
    return _normalize(tuple(None if x is None or y is None else x+y for x,y in zip(a,b)))


def _local_profiles(chart,axes,macros,storage):
    q=chart.modulus;div=tuple(chart.divisors[i] for i in axes);check=storage.check
    by_profile={};metrics={};owner=set(axes)
    for index,(h,cols,off,available) in enumerate(macros):
        check()
        # All linear maps are block diagonal. Every literal translation
        # is local, so conjugates remain local; verify those invariants
        # on all acquired macro states.
        if any(v[i] for j,v in enumerate(cols) if j in owner for i in range(len(chart.divisors)) if i not in owner):
            raise RuntimeError("MODULAR_NORMAL_LAYER_BLOCK")
        local_cols=tuple(tuple(cols[j][i] for i in axes) for j in axes)
        local_off=tuple(off[i] for i in axes)
        vectors=[]
        for v in available:
            local=tuple(v[i] for i in axes)
            if any(local):
                if any(v[i] for i in range(len(v)) if i not in owner):raise RuntimeError("MODULAR_NORMAL_LAYER_TRANSLATION_BLOCK")
                vectors.append(local)
        vectors=tuple(sorted(set(vectors)))
        if vectors not in metrics:
            if vectors:
                metric=compile_modular_translation_metric(vectors,q,check)
                if metric is None:return None
            else:metric=None
            metrics[vectors]=metric;storage.refresh()
        by_profile.setdefault((local_cols,local_off,vectors),[]).append(index)
    groups={};size=prod(q//d for d in div);progress=ProofProgress(check)
    storage.fits(size*(storage.tuple_bytes(len(axes))+len(axes)*getsizeof(q)+2*storage.pointer))
    for number,x in enumerate(product(*[range(0,q,d) for d in div])):
        check();distances=[None]*len(macros)
        for (cols,off,vectors),indices in by_profile.items():
            check();target=add(apply(cols,x,div,q),off,q)
            metric=metrics[vectors]
            hit=(0,None) if metric is None and not any(target) else None if metric is None else metric.query(target,check)
            d=None if hit is None else hit[0]
            for i in indices:distances[i]=d
        normalized=_normalize(distances)
        if normalized is not None:
            rel,scalar=normalized
            if rel not in groups:
                storage.retain(getsizeof(rel)+len(rel)*getsizeof(0)+4*storage.pointer);groups[rel]={}
            bucket=groups[rel]
            if scalar not in bucket:storage.retain(getsizeof(scalar)+getsizeof([])+3*storage.pointer);bucket[scalar]=[]
            storage.retain(getsizeof(x)+len(x)*getsizeof(q)+storage.pointer);bucket[scalar].append(x)
        progress.advance(len(by_profile),(size-number-1)*len(by_profile))
    entries=tuple((rel,base,tuple(rows)) for rel,values in groups.items() for base,rows in values.items())
    histogram={rel:Counter({base:len(rows) for base,rows in values.items()}) for rel,values in groups.items()}
    return entries,histogram,len(by_profile),len(metrics)


@optional_proof
def _prefix_bounds(entries,macros,check,physical_lower=None):
    """Exact maximum local cost differences for every remaining prefix.

    A None entry means a finite target of the second column has no
    finite first-column distance, hence no domination can be proved.
    """
    storage=ProofStorage(check);check=storage.check;m=len(macros)
    # A count of the proposed comparisons, not a hardware constant.
    # If even the preparation cannot certify a strict row advantage
    # over the known physical orbit, keep the exact unpruned method.
    if physical_lower is not None and m*m*sum(len(rows) for rows in entries)>=physical_lower:return None
    storage.fits((len(entries)+1)*m*m*(storage.pointer+getsizeof(0)))
    current=tuple((0,)*m for _ in range(m));out=[current]
    progress=ProofProgress(check)
    for block in entries:
        check();rows=tuple(dict.fromkeys(rel for rel,_,_ in block))
        storage.fits(m*len(rows)*storage.pointer)
        eligible=tuple(tuple(row for row in rows if row[j] is not None) for j in range(m))
        if any(not group for group in eligible):return None
        child=[]
        for i in range(m):
            values=[]
            for j in range(m):
                check()
                if current[i][j] is None:values.append(None);continue
                group=eligible[j]
                if any(row[i] is None for row in group):values.append(None);continue
                values.append(current[i][j]+max(row[i]-row[j] for row in group))
            child.append(tuple(values))
        current=tuple(child);out.append(current)
        progress.advance(m*m,(len(entries)+1-len(out))*m*m)
    return tuple(out)


def _prune_rel(rel,bounds,costs):
    if bounds is None:return rel,0,0
    live=tuple(i for i,v in enumerate(rel) if v is not None)
    if len(live)<2:return rel,0,0
    scores=tuple(None if v is None else v+h for v,h in zip(rel,costs))
    def dominates(i,j):
        b=bounds[i][j]
        return b is not None and scores[i]+b<=scores[j]
    removed=set()
    for j in live:
        for i in live:
            if i==j:continue
            if dominates(i,j) and (i<j or not dominates(j,i)):
                removed.add(j);break
    if not removed:return rel,0,0
    result=_normalize(tuple(None if i in removed else v for i,v in enumerate(rel)))
    if result is None:raise RuntimeError("MODULAR_NORMAL_DOMINANCE_CYCLE")
    return *result,len(removed)


def _project_entries(entries,keep,storage):
    groups={};check=storage.check
    for rel,base,rows in entries:
        check();normalized=_normalize(tuple(rel[j] for j in keep))
        if normalized is None:continue
        values,shift=normalized;scalar=base+shift;key=values,scalar
        if key not in groups:
            storage.retain(getsizeof(key)+getsizeof(values)+len(values)*getsizeof(0)+3*storage.pointer)
            groups[key]=[]
        storage.retain(len(rows)*storage.pointer)
        groups[key].extend(rows)
    output=tuple((rel,base,tuple(rows)) for (rel,base),rows in groups.items())
    histogram={}
    for rel,base,rows in output:histogram.setdefault(rel,Counter())[base]=len(rows)
    return output,histogram


def _convolve(a,b,storage,physical_lower,bounds=None,costs=None):
    check=storage.check;out={};progress=ProofProgress(check);left=len(a)*len(b);done=0;rows=0
    pruned=0;pruned_rows=0;cache={}
    for p,pa in a.items():
        for s,pb in b.items():
            check();joined=_join(p,s);done+=1
            if joined is not None:
                rel,shift=joined
                if bounds is not None:
                    cached=cache.get(rel)
                    if cached is None:
                        cached=_prune_rel(rel,bounds,costs)
                        # Cache only exact relative rows under the same
                        # prefix certificate; optional memory refusal
                        # simply recomputes the comparison.
                        from .structural_storage import ProofStorageExceeded
                        try:
                            storage.retain(getsizeof(rel)+getsizeof(cached)+len(rel)*getsizeof(0)+4*storage.pointer)
                            cache[rel]=cached
                        except ProofStorageExceeded:pass
                    rel,extra,removed=cached;shift+=extra
                    pruned+=removed;pruned_rows+=bool(removed)
                if rel not in out:
                    storage.retain(getsizeof(rel)+len(rel)*getsizeof(0)+4*storage.pointer)
                    out[rel]=Counter()
                hist=out[rel]
                for x,w in pa.items():
                    for y,z in pb.items():
                        check();k=x+y+shift
                        if k not in hist:
                            storage.retain(getsizeof(k)+getsizeof(w*z)+4*storage.pointer);rows+=1
                            # Strict representation gain, not a time estimate.
                            if rows>=physical_lower:return None
                        hist[k]+=w*z
            progress.advance(1,left-done)
    return out,pruned,pruned_rows


@dataclass(frozen=True)
class ModularNormalLayers:
    chart:object
    blocks:tuple
    entries:tuple
    suffix:tuple
    shared_cost:tuple
    sizes:tuple
    facts:dict
    backend="analytic_modular_affine_normal_layers"
    @property
    def domain(self):return sum(self.sizes)
    @property
    def start(self):return tuple(self.chart.decode((0,)*len(self.chart.divisors)))
    def layer_sizes(self):return self.sizes

    def iter_layer_states(self,depth):
        if not 0<=depth<len(self.sizes):return
        zero=(0,)*len(self.shared_cost);z=[0]*len(self.chart.divisors)
        def feasible(prefix,base,index):
            for rel,hist in self.suffix[index].items():
                values=[h+a+b for h,a,b in zip(self.shared_cost,prefix,rel) if a is not None and b is not None]
                if values and hist.get(depth-base-min(values),0):return True
            return False
        def choices(index,prefix,base):
            for rel,scalar,rows in self.entries[index]:
                joined=_join(prefix,rel)
                if joined is None:continue
                v,shift=joined;value=base+scalar+shift
                if feasible(v,value,index+1):
                    for row in rows:yield v,value,row
        if not feasible(zero,0,0):return
        stack=[choices(0,zero,0)]
        while stack:
            item=next(stack[-1],None)
            if item is None:stack.pop();continue
            prefix,base,row=item;index=len(stack)-1
            for i,x in zip(self.blocks[index],row):z[i]=x
            if index+1==len(self.blocks):yield tuple(self.chart.decode(tuple(z)))
            else:stack.append(choices(index+1,prefix,base))


@optional_proof
def compile_modular_normal_layers(graph,check,*,require_coupled=False,use_dominance=True):
    storage=ProofStorage(check);check=storage.check
    chart=compile_modular_affine_chart(graph,check)
    if chart is None:return None
    blocks=_partition(chart,check)
    if len(blocks)<2:return None
    if require_coupled:
        I=identity_columns(chart.divisors);owner={i:k for k,axes in enumerate(blocks) for i in axes}
        coupled=False
        for cols,bias in zip(chart.columns,chart.biases):
            check()
            if cols==I:continue
            affected={owner[i] for i,v in enumerate(bias) if v}
            affected.update(owner[j] for j,(v,e) in enumerate(zip(cols,I)) if v!=e)
            if len(affected)>1:coupled=True;break
        if not coupled:return None
    local_sizes=tuple(prod(chart.modulus//chart.divisors[i] for i in axes) for axes in blocks)
    if sum(local_sizes)>=chart.lower_bound:return None
    bound=modular_shared_group_bound(chart,check)
    if bound is None:return None
    macros=_macros(chart,bound["macro_upper"],storage)
    if macros is None:return None
    entries=[];hists=[];profile_counts=[];metric_counts=[]
    for axes in blocks:
        check();result=_local_profiles(chart,axes,macros,storage)
        if result is None:return None
        e,h,p,m=result;entries.append(e);hists.append(h);profile_counts.append(p);metric_counts.append(m)
        storage.refresh()
    result=assemble_macro_histograms(entries,hists,tuple(x[0] for x in macros),chart.lower_bound,chart.domain,
                                     storage,use_dominance=use_dominance)
    if result is None:return None
    entries,suffix,shared_cost,sizes,facts=result
    facts.update(modular_affine_chart=chart.evidence(),shared_group=bound,macro_states=len(macros),
                 local_domains=list(local_sizes),local_profile_counts=profile_counts,local_metric_counts=metric_counts)
    return ModularNormalLayers(chart,blocks,entries,suffix,shared_cost,sizes,facts)


@optional_proof
def assemble_macro_histograms(entries,hists,shared_cost,physical_lower,hull_upper,storage,*,use_dominance=True):
    check=storage.check
    bounds=_prefix_bounds(entries,shared_cost,check,physical_lower) if use_dominance else None
    global_removed=0
    if bounds is not None:
        rel,_,global_removed=_prune_rel((0,)*len(shared_cost),bounds[-1],shared_cost)
        if global_removed:
            keep=tuple(i for i,v in enumerate(rel) if v is not None)
            try:
                projected=tuple(_project_entries(rows,keep,storage) for rows in entries)
                smaller=tuple(tuple(tuple(row[j] for j in keep) for i,row in enumerate(matrix) if i in keep) for matrix in bounds)
            except (ProofUnavailable,MemoryError):
                # A projection workspace refusal should not discard
                # already acquired full exact local evidence.
                global_removed=0
            else:
                entries=[e for e,_ in projected];hists=[h for _,h in projected]
                bounds=smaller;shared_cost=tuple(shared_cost[j] for j in keep)
            storage.refresh()
    suffix=[None]*(len(entries)+1)
    suffix[-1]={(0,)*len(shared_cost):Counter({0:1})}
    pruned=[];pruned_rows=[]
    for i in reversed(range(len(entries))):
        check();result=_convolve(hists[i],suffix[i+1],storage,physical_lower,
                                 None if bounds is None else bounds[i],shared_cost)
        if result is None:return None
        suffix[i],p,r=result;pruned.append(p);pruned_rows.append(r)
        storage.refresh()
    counts=Counter()
    for rel,hist in suffix[0].items():
        check();value=min(d+h for d,h in zip(rel,shared_cost) if d is not None)
        for base,w in hist.items():counts[base+value]+=w
    if not counts or counts[0]!=1:raise RuntimeError("MODULAR_NORMAL_LAYER_ROOT")
    storage.fits(storage.tuple_bytes(max(counts)+1))
    sizes=tuple(counts[i] for i in range(max(counts)+1))
    if any(not x for x in sizes) or not physical_lower<=sum(sizes)<=hull_upper:
        raise RuntimeError("MODULAR_NORMAL_LAYER_HISTOGRAM")
    facts=dict(relative_histogram_rows=[sum(len(x) for x in row.values()) for row in suffix],
               conditional_dominance=bounds is not None,globally_dominated_macros=global_removed,
               retained_macro_columns=len(shared_cost),
               dominated_column_incidents_by_suffix=list(reversed(pruned)),
               pruned_profile_pairs_by_suffix=list(reversed(pruned_rows)))
    return tuple(entries),tuple(suffix),shared_cost,sizes,facts
