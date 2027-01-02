"""Exact-length suffix existence on finite residue ideal products."""
from collections import deque
from dataclasses import dataclass
from sys import getsizeof

from .cyclic_module_translation import _cyclic_order
from .modular_affine_chart import apply,add,sub,identity_columns
from .modular_affine_normal_nearest import _advance,compile_modular_normal_nearest
from .modular_translation_metric import compile_modular_translation_metric
from .structural_storage import ProofStorage,ProofProgress,ProofUnavailable,optional_proof


def padding_order(chart,check):
    identity=identity_columns(chart.divisors)
    return min((_cyclic_order(v,chart.modulus,check) for A,v in zip(chart.columns,chart.biases)
                if A==identity),default=None)


@dataclass(frozen=True)
class _ModularSuffix:
    q:int
    div:tuple
    period:int
    profiles:tuple
    labels:tuple
    targets:dict

    def feasible(self,state,length,check):
        q=self.q;m=self.period
        for h,targets,metric in self.profiles:
            check();t=length-h
            if t<0:break
            residue=(q//m)*(t%m)
            for target in targets:
                check();z=sub(target,state,q)
                if m>1:z=(*z,residue)
                value=metric.query(z,check)
                if value is not None and value[0]<=t:return True
        return False


@optional_proof
def compile_modular_suffix(chart,targets,maximum,check):
    storage=ProofStorage(check);check=storage.check
    q=chart.modulus;div=chart.divisors;r=len(div);identity=identity_columns(div);zero=(0,)*r
    pure=[];shared=set();labels={}
    for label,(A,b,inv) in enumerate(zip(chart.columns,chart.biases,chart.inverses)):
        check();labels.setdefault((A,b),[]).append(label)
        if A==identity:pure.append((b,label))
        else:shared.add((inv,sub(zero,apply(inv,b,div,q),q)))
    if not any(any(v) for v,_ in pure) or not shared:return None
    m=padding_order(chart,check)
    goals={}
    for i,target in targets:
        check()
        try:z=chart.encode(target)
        except ValueError:continue
        if z in goals and goals[z]!=i:raise ValueError("DUPLICATE_MODULAR_WINDOW_TARGET")
        goals[z]=i
    root=(identity,zero,frozenset(v for v,_ in pure))
    pending=deque([(0,root)]);seen={(root,0)};metrics={};profiles=[];progress=ProofProgress(check)
    def retain(state):
        cols,off,available=state
        storage.retain(getsizeof(state)+getsizeof(cols)+getsizeof(available)+
                       sum(getsizeof(v)+len(v)*(storage.pointer+getsizeof(q)) for v in (*cols,*available))+
                       len(goals)*(storage.tuple_bytes(r)+r*getsizeof(q))+8*storage.pointer)
    retain(root)
    while pending:
        check();h,state=pending.popleft();cols,off,available=state
        if available not in metrics:
            vectors=tuple(sorted((*v,q//m) if m>1 else v for v in available))
            metric=compile_modular_translation_metric(vectors,q,check)
            if metric is None:return None
            metrics[available]=metric;storage.refresh()
        projected=tuple(add(apply(cols,z,div,q),off,q) for z in goals)
        profiles.append((h,projected,metrics[available]))
        if h>=maximum:continue
        for inv in shared:
            check();child=_advance(state,inv,pure,div,q);key=child,(h+1)%m
            if key in seen:continue
            retain(child);seen.add(key);pending.append((h+1,child))
        progress.advance(len(shared),len(pending)*len(shared))
    return _ModularSuffix(q,div,m,tuple(profiles),tuple((A,b,tuple(ids)) for (A,b),ids in labels.items()),goals),len(metrics)


@dataclass(frozen=True)
class ModularNormalWindow:
    proof:object
    suffix:object
    facts:dict
    exact_count:object=None
    backend="analytic_modular_affine_normal_window"
    @property
    def count(self):return self.exact_count
    def evidence(self):return dict(self.facts)
    def candidates(self,length,check):
        if self.proof.result is None:return
        if not 0<=length<=self.facts["modular_normal_suffix_max_length"]:raise ValueError("MODULAR_WINDOW_LENGTH")
        oracle=self.suffix;q=oracle.q;div=oracle.div;root=(0,)*len(div)
        if length==0:
            if root in oracle.targets:yield (),oracle.targets[root]
            return
        if not oracle.feasible(root,length,check):return
        cache={};storage=ProofStorage(check);use_cache=True
        def feasible(x,left):
            nonlocal use_cache
            key=x,left
            if key in cache:return cache[key]
            yes=oracle.feasible(x,left,check)
            if use_cache:
                try:
                    storage.retain(getsizeof(key)+getsizeof(x)+len(x)*getsizeof(q)+5*storage.pointer)
                    cache[key]=yes
                except (ProofUnavailable,MemoryError):use_cache=False;cache.clear()
            return yes
        def choices(x,left):
            for A,b,ids in oracle.labels:
                check();y=add(apply(A,x,div,q),b,q)
                if left==1:
                    if y not in oracle.targets:continue
                elif not feasible(y,left-1):continue
                for label in ids:yield label,y
        stack=[choices(root,length)];word=[]
        while stack:
            check();item=next(stack[-1],None)
            if item is None:
                stack.pop()
                if word:word.pop()
                continue
            label,child=item
            if len(stack)==length:yield (*word,label),oracle.targets[child]
            else:word.append(label);stack.append(choices(child,length-len(word)))


@optional_proof
def compile_modular_normal_window(chart,targets,extra,check):
    if type(extra) is not int or extra<0:raise ValueError("MODULAR_WINDOW_LENGTH")
    proof=compile_modular_normal_nearest(chart,targets,check)
    if proof is None:return None
    if proof.result is None:return ModularNormalWindow(proof,None,{},0)
    maximum=proof.result[0]+extra
    result=compile_modular_suffix(chart,targets,maximum,check)
    if result is None:return None
    suffix,metrics=result
    facts=dict(modular_normal_padding_order=suffix.period,
        modular_normal_suffix_profiles=len(suffix.profiles),modular_normal_suffix_metrics=metrics,
        modular_normal_suffix_max_length=maximum)
    exact=None
    if getattr(check,"remaining_seconds",None) is None:
        from .modular_affine_normal_counts import count_modular_normal_words
        counted=count_modular_normal_words(chart,targets,maximum,check,require_gain=True)
        if counted is not None:
            histogram,details=counted;distance=proof.result[0]
            exact=sum(histogram[distance:])
            facts["commuting_window_lengths"]=[dict(length=d,count=histogram[d]) for d in range(distance,maximum+1)]
            facts["modular_normal_count_profile_work"]=sum(x[2] for x in details)
            facts["modular_normal_count_macro_states"]=sum(x[1] for x in details)
            facts["modular_normal_window_count_status"]="EXACT"
        else:facts["modular_normal_window_count_status"]="OPTIONAL_PROOF_DECLINED"
    else:facts["modular_normal_window_count_status"]="DEFERRED_OUTPUT_DEADLINE"
    return ModularNormalWindow(proof,suffix,facts,exact)
