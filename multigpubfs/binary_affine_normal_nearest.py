"""Exact nearest words for binary affine actions via translation normal forms.

For a fixed shared subsequence, every translation can be moved to the
root by conjugating with the inverse prefix linear map. Over GF(2)
two equal conjugated translations cancel. The exact minimum number of
translation labels is an ordinary XOR word metric on their union.
"""
from collections import deque
from dataclasses import dataclass
from sys import getsizeof

from .permutation_coordinates import XorOrbit
from .structural_storage import ProofStorage,ProofProgress,optional_proof
from .workload_geometry import XorGeneratorRelations


def _apply(cols,mask):
    out=0
    while mask:
        bit=mask&-mask;out^=cols[bit.bit_length()-1];mask^=bit
    return out


def _inverse(cols,check):
    rows={}
    for j,value in enumerate(cols):
        check();coef=1<<j
        while value:
            p=value.bit_length()-1
            if p not in rows:rows[p]=(value,coef);break
            row,other=rows[p];value^=row;coef^=other
        else:return None
    result=[]
    for j in range(len(cols)):
        check();value=1<<j;coef=0
        while value:
            p=value.bit_length()-1
            row,other=rows[p];value^=row;coef^=other
        result.append(coef)
    return tuple(result)


def _advance(transform,inverse,translation_masks,check):
    cols,bias,available=transform
    inv,offset=inverse
    cols1=tuple(_apply(cols,x) for x in inv)
    bias1=bias^_apply(cols,offset)
    check()
    return cols1,bias1,available|frozenset(_apply(cols1,v) for v,_ in translation_masks)


@dataclass(frozen=True)
class _BitCoordinates:
    domain:int
    def encode(self,state):return state


def _metric(r,masks,check):
    plan=XorOrbit._compile_masks(_BitCoordinates(1<<r),0,masks,check=check)
    if plan.has_analytic_distance:return plan
    return XorGeneratorRelations.compile(plan,check)


@dataclass(frozen=True)
class BinaryAffineNormalNearest:
    targets:tuple
    result:object
    facts:dict
    backend="analytic_binary_affine_normal_nearest"
    def nearest(self,targets,check):
        check()
        if tuple(targets)!=self.targets:raise ValueError("NORMAL_FORM_TARGET_MISMATCH")
        return self.result
    def evidence(self):return dict(self.facts)


@optional_proof
def compile_binary_normal_nearest(chart,targets,check):
    """No mask or graph family is assumed; use the certified affine action."""
    storage=ProofStorage(check);check=storage.check;r=chart.bits
    identity=tuple(1<<j for j in range(r))
    pure=[];shared=[]
    for label,(cols,bias) in enumerate(zip(chart.columns,chart.biases)):
        check()
        if cols==identity:
            if bias:pure.append((bias,label))
        else:
            inv=_inverse(cols,check)
            if inv is None:return None
            shared.append((label,(inv,_apply(inv,bias))))
    if not pure or not shared:return None
    # Admit every physical target separately, keeping its public ID.
    eligible=[]
    for index,target in targets:
        check()
        try:row=chart.encode(target)
        except ValueError:continue
        eligible.append((index,target,sum(x<<i for i,x in enumerate(row[:-1]))))
    if not eligible:return BinaryAffineNormalNearest(tuple(targets),None,dict(normal_form_macro_states=0))
    root=(identity,0,frozenset(v for v,_ in pure))
    pending=deque([root]);depths={root:0};parent={}
    cap=(1<<r)-1;best=None;work=0;metric_calls=0;last_masks=None;metric=None
    progress=ProofProgress(check)
    def retain(state):
        cols,_,masks=state
        storage.retain(getsizeof(state)+getsizeof(cols)+getsizeof(masks)+
                       sum(getsizeof(v) for v in cols)+sum(getsizeof(v) for v in masks)+8*storage.pointer)
    retain(root)
    footprint=getsizeof(depths)+getsizeof(parent)
    while pending:
        check();state=pending.popleft();depth=depths[state]
        if depth>cap:continue
        cols,bias,available=state
        masks=tuple(sorted(available))
        if masks!=last_masks:
            metric=_metric(r,masks,check);metric_calls+=1;last_masks=masks
            if metric is None:return None
        for index,target,mask in eligible:
            check()
            residual=_apply(cols,mask)^bias
            try:rank=metric.encode(residual)
            except ValueError:continue
            distance=depth+metric.distance(rank)
            if best is None or (distance,index)<best[:2]:
                if distance>cap:continue
                chosen=tuple(masks[i] for i in metric.shortest_word(rank))
                best=distance,index,target,state,chosen;cap=distance
        if depth>=cap:continue
        for label,inv in shared:
            check();child=_advance(state,inv,pure,check);work+=1
            if child in depths:continue
            retain(child);depths[child]=depth+1;parent[child]=(state,label);pending.append(child)
        current=getsizeof(depths)+getsizeof(parent)
        if current!=footprint:storage.refresh();footprint=current
        progress.advance(len(shared),len(pending)*len(shared))
    result=None
    if best is not None:
        distance,index,target,state,chosen=best
        labels=[]
        while state!=root:
            check();state,label=parent[state];labels.append(label)
        labels.reverse()
        # Reconstruct one occurrence at a concrete prefix for each
        # selected conjugate; all other occurrences were only aliases.
        missing=set(chosen)
        if len(missing)!=len(chosen):raise RuntimeError("NORMAL_FORM_REPEATED_MINIMUM_VECTOR")
        inverses=dict(shared);state=root;word=[]
        for label in (*labels,None):
            check()
            for vector,translation_label in pure:
                conjugate=_apply(state[0],vector)
                if conjugate in missing:
                    word.append(translation_label);missing.remove(conjugate)
            if label is not None:
                word.append(label);state=_advance(state,inverses[label],pure,check)
        if missing or len(word)!=distance:raise RuntimeError("NORMAL_FORM_WORD_RECONSTRUCTION")
        result=distance,index,target,tuple(word)
    return BinaryAffineNormalNearest(tuple(targets),result,
        dict(normal_form_macro_states=len(depths),normal_form_macro_advances=work,
             normal_form_metric_compilations=metric_calls,normal_form_translation_labels=len(pure),
             normal_form_shared_labels=len(shared)))


@optional_proof
def single_shared_word_bound(chart,source,check):
    """A structural admission priority, not a speed prediction.

    If every nontranslation label has the same induced affine map, its
    source permutation order is an upper bound on that map's period.
    All available conjugates have saturated after one period. A second
    period visits every remaining distinct macro state.
    """
    from math import lcm
    storage=ProofStorage(check);r=chart.bits;identity=tuple(1<<j for j in range(r))
    candidates={};pure=False
    for label,(cols,bias) in enumerate(zip(chart.columns,chart.biases)):
        check()
        if cols==identity:pure=pure or bool(bias)
        else:candidates.setdefault((cols,bias),label)
    if not pure or len(candidates)!=1:return None
    label=next(iter(candidates.values()))
    move=source._data["action"]["generators"][label]
    storage.fits(len(move)+getsizeof(bytearray()));seen=bytearray(len(move));period=1
    for i in range(len(move)):
        check()
        if seen[i]:continue
        length=0;j=i
        while not seen[j]:
            check();seen[j]=1;length+=1;j=move[j]
        period=lcm(period,length)
        # A larger upper bound cannot establish the proposed strict
        # geometry improvement, irrespective of the remaining cycles.
        if 2*period>=chart.lower_bound:return None
    return 2*period
