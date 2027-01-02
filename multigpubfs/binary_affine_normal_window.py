"""Exact affine labelled-window streaming with parity-augmented suffix proofs."""
from collections import deque
from dataclasses import dataclass
from sys import getsizeof

from .binary_affine_normal_nearest import _apply,_inverse,_metric,compile_binary_normal_nearest
from .binary_affine_normal_counts import count_binary_normal_words
from .structural_storage import ProofStorage,ProofProgress,ProofUnavailable,optional_proof


@dataclass(frozen=True)
class _SuffixProfile:
    shared_steps:int
    targets:tuple
    metric:object


@dataclass(frozen=True)
class _SuffixOracle:
    rank:int
    profiles:tuple
    labels:tuple
    targets:dict

    def feasible(self,state,remaining,check):
        for p in self.profiles:
            check();t=remaining-p.shared_steps
            if t<0:break
            parity=(t&1)<<self.rank
            for target in p.targets:
                check()
                try:rank=p.metric.encode((target^state)|parity)
                except ValueError:continue
                if p.metric.distance(rank)<=t:return True
        return False


@optional_proof
def _compile_suffix_oracle(chart,targets,maximum,check):
    storage=ProofStorage(check);check=storage.check;r=chart.bits
    identity=tuple(1<<j for j in range(r));pure=[];shared={};labels={}
    for label,(cols,bias) in enumerate(zip(chart.columns,chart.biases)):
        check();labels.setdefault((cols,bias),[]).append(label)
        if cols==identity:pure.append(bias)
        else:shared[cols,bias]=True
    if not any(pure) or not shared:return None
    inverses=[]
    for A,b in shared:
        inv=_inverse(A,check)
        if inv is None:return None
        inverses.append((inv,_apply(inv,b)))
    goals={}
    for index,target in targets:
        check()
        try:row=chart.encode(target)
        except ValueError:continue
        mask=sum(x<<i for i,x in enumerate(row[:-1]))
        if mask in goals and goals[mask]!=index:raise ValueError("DUPLICATE_AFFINE_WINDOW_TARGET")
        goals[mask]=index
    states=[];metrics={};parity_bit=1<<r
    root=(identity,0,frozenset(pure),0)
    seen={root};pending=deque([(0,root)]);progress=ProofProgress(check)
    def retain(key):
        prefix,offset,available,parity=key
        storage.retain(getsizeof(key)+getsizeof(prefix)+getsizeof(available)+
                       sum(getsizeof(x) for x in prefix)+sum(getsizeof(x) for x in available)+
                       len(goals)*(storage.pointer+getsizeof(offset))+6*storage.pointer)
    retain(root)
    while pending:
        check();h,key=pending.popleft();prefix,offset,available,parity=key
        if available not in metrics:
            plan=_metric(r+1,tuple(sorted(v|parity_bit for v in available)),check)
            if plan is None:return None
            metrics[available]=plan
            storage.refresh()
        projected=tuple(_apply(prefix,target)^offset for target in goals)
        states.append(_SuffixProfile(h,projected,metrics[available]))
        if h>=maximum:continue
        for inv,offset_inv in inverses:
            check()
            next_cols=tuple(_apply(prefix,v) for v in inv)
            next_offset=offset^_apply(prefix,offset_inv)
            next_available=available|frozenset(_apply(next_cols,v) for v in pure)
            child=next_cols,next_offset,next_available,parity^1
            # Any later occurrence of the identical macro state has
            # fewer translation slots of the same parity. BFS retains
            # its minimum shared length, even with many shared maps.
            if child in seen:continue
            retain(child);seen.add(child);pending.append((h+1,child))
        progress.advance(len(inverses),len(pending)*len(inverses))
    return _SuffixOracle(r,tuple(states),tuple((cols,b,tuple(ids)) for (cols,b),ids in labels.items()),goals),len(metrics)


@dataclass(frozen=True)
class BinaryAffineNormalWindow:
    proof:object
    suffix:object
    facts:dict
    exact_count:object=None
    backend="analytic_binary_affine_normal_window"

    @property
    def count(self):return self.exact_count

    def evidence(self):return dict(self.facts)

    def candidates(self,length,check):
        if self.proof.result is None:return
        if type(length) is not int or not 0<=length<=self.facts["normal_form_suffix_max_length"]:
            raise ValueError("BINARY_NORMAL_WINDOW_SUFFIX_LENGTH")
        oracle=self.suffix
        if length==0:
            if 0 in oracle.targets:yield (),oracle.targets[0]
            return
        if not oracle.feasible(0,length,check):return
        # Optional cache of exact feasibility. Memory refusal disables it,
        # never weakens pruning or changes the returned labelled words.
        cache={};storage=ProofStorage(check);use_cache=True
        def feasible(state,left):
            nonlocal use_cache
            key=state,left
            if key in cache:return cache[key]
            result=oracle.feasible(state,left,check)
            if use_cache:
                try:
                    storage.retain(getsizeof(key)+getsizeof(state)+getsizeof(left)+4*storage.pointer)
                    cache[key]=result
                except (ProofUnavailable,MemoryError):
                    use_cache=False;cache.clear()
            return result
        def choices(state,left):
            for cols,bias,aliases in oracle.labels:
                check();child=_apply(cols,state)^bias
                if left==1:
                    if child not in oracle.targets:continue
                elif not feasible(child,left-1):continue
                for label in aliases:yield label,child
        stack=[choices(0,length)];word=[]
        while stack:
            check();item=next(stack[-1],None)
            if item is None:
                stack.pop()
                if word:word.pop()
                continue
            label,child=item
            if len(stack)==length:
                yield (*word,label),oracle.targets[child]
            else:
                word.append(label);stack.append(choices(child,length-len(word)))


@optional_proof
def compile_binary_normal_window(chart,targets,extra,check,*,output_bounded=False):
    if type(extra) is not int or extra<0:raise ValueError("BINARY_NORMAL_WINDOW_LENGTH")
    identity=tuple(1<<j for j in range(chart.bits))
    shared={(cols,bias) for cols,bias in zip(chart.columns,chart.biases) if cols!=identity}
    if not shared:return None
    proof=compile_binary_normal_nearest(chart,targets,check)
    if proof is None:return None
    if proof.result is None:return BinaryAffineNormalWindow(proof,None,{},0)
    distance=proof.result[0];maximum=distance+extra
    result=_compile_suffix_oracle(chart,targets,maximum,check)
    if result is None:return None
    suffix,metrics=result
    facts=dict(normal_form_suffix_profiles=len(suffix.profiles),normal_form_suffix_metrics=metrics,
               normal_form_suffix_max_length=maximum)
    exact=None
    # As in other analytic windows, optional total counting must not
    # consume a deadline already reserved for a complete exact stream.
    if getattr(check,"remaining_seconds",None) is None:
        counted=count_binary_normal_words(chart,targets,maximum,check,require_gain=True)
        if counted is not None:
            histogram,details=counted
            exact=sum(histogram[distance:])
            facts["commuting_window_lengths"]=[dict(length=d,count=histogram[d]) for d in range(distance,maximum+1)]
            facts["normal_form_count_character_work"]=max(x[2] for x in details)
            facts["normal_form_count_signature_upper"]=max(x[3] for x in details)
            facts["normal_form_count_macro_states"]=sum(x[4] for x in details)
            facts["normal_form_window_count_status"]="EXACT"
        else:facts["normal_form_window_count_status"]="OPTIONAL_PROOF_DECLINED"
    else:facts["normal_form_window_count_status"]="DEFERRED_OUTPUT_DEADLINE"
    return BinaryAffineNormalWindow(proof,suffix,facts,exact)
