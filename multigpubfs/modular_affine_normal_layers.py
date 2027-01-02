"""Exact full layer counts from joint relative macro-distance histograms."""
from collections import Counter,deque
from dataclasses import dataclass
from itertools import product
from math import prod
from sys import getsizeof

from .modular_affine_chart import compile_modular_affine_chart,identity_columns,apply,add,sub
from .modular_affine_normal_nearest import _advance,modular_shared_group_bound
from .modular_translation_metric import compile_modular_translation_metric
from .structural_storage import ProofStorage,ProofProgress,optional_proof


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


def _convolve(a,b,storage,physical_lower):
    check=storage.check;out={};progress=ProofProgress(check);left=len(a)*len(b);done=0;rows=0
    for p,pa in a.items():
        for s,pb in b.items():
            check();joined=_join(p,s);done+=1
            if joined is not None:
                rel,shift=joined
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
    return out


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
def compile_modular_normal_layers(graph,check,*,require_coupled=False):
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
    suffix=[None]*(len(blocks)+1);shared_cost=tuple(x[0] for x in macros)
    suffix[-1]={(0,)*len(macros):Counter({0:1})}
    for i in reversed(range(len(blocks))):
        check();suffix[i]=_convolve(hists[i],suffix[i+1],storage,chart.lower_bound)
        if suffix[i] is None:return None
        storage.refresh()
    counts=Counter()
    for rel,hist in suffix[0].items():
        check();value=min(d+h for d,h in zip(rel,shared_cost) if d is not None)
        for base,w in hist.items():counts[base+value]+=w
    if not counts or counts[0]!=1:raise RuntimeError("MODULAR_NORMAL_LAYER_ROOT")
    storage.fits(storage.tuple_bytes(max(counts)+1))
    sizes=tuple(counts[i] for i in range(max(counts)+1))
    if any(not x for x in sizes) or not chart.lower_bound<=sum(sizes)<=chart.domain:
        raise RuntimeError("MODULAR_NORMAL_LAYER_HISTOGRAM")
    facts=dict(modular_affine_chart=chart.evidence(),shared_group=bound,macro_states=len(macros),
               local_domains=list(local_sizes),local_profile_counts=profile_counts,local_metric_counts=metric_counts,
               relative_histogram_rows=[sum(len(x) for x in row.values()) for row in suffix])
    return ModularNormalLayers(chart,blocks,tuple(entries),tuple(suffix),shared_cost,sizes,facts)
