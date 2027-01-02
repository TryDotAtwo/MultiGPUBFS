"""Exact conjugated-translation nearest words over finite residue ideals."""
from collections import Counter,deque
from dataclasses import dataclass
from math import gcd,lcm,prod
from sys import getsizeof

from .modular_affine_chart import apply,add,sub,identity_columns
from .modular_translation_metric import compile_modular_translation_metric
from .incoming_credit import _modular_reduce
from .structural_storage import ProofStorage,ProofProgress,optional_proof


def _advance(state,inverse,pure,div,q):
    cols,offset,available=state;inv,bias=inverse
    new_cols=tuple(apply(cols,v,div,q) for v in inv)
    new_offset=add(offset,apply(cols,bias,div,q),q)
    return new_cols,new_offset,available|frozenset(apply(new_cols,v,div,q) for v,_ in pure)


@dataclass(frozen=True)
class ModularNormalNearest:
    targets:tuple
    result:object
    facts:dict
    backend="analytic_modular_affine_normal_nearest"
    def nearest(self,targets,check):
        check()
        if tuple(targets)!=self.targets:raise ValueError("MODULAR_NORMAL_TARGET_MISMATCH")
        return self.result
    def evidence(self):return dict(self.facts)


@optional_proof
def compile_modular_normal_nearest(chart,targets,check):
    storage=ProofStorage(check);check=storage.check
    q=chart.modulus;div=chart.divisors;r=len(div);identity=identity_columns(div);zero=(0,)*r
    pure=[];shared=[]
    for label,(cols,bias,inv) in enumerate(zip(chart.columns,chart.biases,chart.inverses)):
        check()
        if cols==identity:
            if any(bias):pure.append((bias,label))
        else:shared.append((label,(inv,sub(zero,apply(inv,bias,div,q),q))))
    if not pure or not shared:return None
    goals=[]
    for index,target in targets:
        check()
        try:z=chart.encode(target)
        except ValueError:continue
        goals.append((index,target,z))
    root=(identity,zero,frozenset(v for v,_ in pure))
    pending=deque([root]);depths={root:0};parents={};best=None;cap=chart.domain-1
    last=None;metric=None;metric_calls=0;advances=0;progress=ProofProgress(check);backends=set()
    def retain(state):
        cols,bias,available=state
        storage.retain(getsizeof(state)+getsizeof(cols)+getsizeof(bias)+getsizeof(available)+
                       sum(getsizeof(v)+len(v)*(storage.pointer+getsizeof(q)) for v in (*cols,*available))+8*storage.pointer)
    retain(root)
    while pending:
        check();state=pending.popleft();h=depths[state]
        if h>cap:continue
        cols,offset,available=state
        vectors=tuple(sorted(available))
        if vectors!=last:
            metric=compile_modular_translation_metric(vectors,q,check);last=vectors;metric_calls+=1
            if metric is None:return None
            backends.add(metric.backend)
        for i,target,z in goals:
            check();residual=add(apply(cols,z,div,q),offset,q)
            found=metric.query(residual,check)
            if found is None:continue
            d,local=found;distance=h+d
            if distance<=cap and (best is None or (distance,i)<best[:2]):
                best=(distance,i,target,state,vectors,metric,local);cap=distance
        if h>=cap:continue
        for label,inv in shared:
            check();child=_advance(state,inv,pure,div,q);advances+=1
            if child in depths:continue
            retain(child);depths[child]=h+1;parents[child]=(state,label);pending.append(child)
        progress.advance(len(shared),len(pending)*len(shared))
    result=None
    if best is not None:
        distance,index,target,state,vectors,metric,local=best
        labels=[]
        while state!=root:
            check();state,label=parents[state];labels.append(label)
        labels.reverse()
        storage.fits(storage.tuple_bytes(distance)+distance*storage.pointer)
        wanted=Counter(vectors[i] for i in metric.word(local,check));word=[];inverses=dict(shared);state=root
        for label in (*labels,None):
            check()
            for v,g in pure:
                vector=apply(state[0],v,div,q)
                n=wanted.pop(vector,0)
                for _ in range(n):check();word.append(g)
            if label is not None:
                word.append(label);state=_advance(state,inverses[label],pure,div,q)
        if wanted or len(word)!=distance:raise RuntimeError("MODULAR_NORMAL_WITNESS")
        result=distance,index,target,tuple(word)
    return ModularNormalNearest(tuple(targets),result,
        dict(modular_normal_macro_states=len(depths),modular_normal_macro_advances=advances,
             modular_normal_metric_compilations=metric_calls,modular_normal_metric_backends=sorted(backends),
             modular_affine_chart=chart.evidence()))


@optional_proof
def modular_shared_group_bound(chart,check):
    """Cardinality bound via Hom(V/K,H) on the actual augmented ideal group."""
    storage=ProofStorage(check);check=storage.check;q=chart.modulus;div=chart.divisors
    r=len(div);adiv=(*div,1);n=r+1;identity=identity_columns(div);I=identity_columns(adiv)
    zero=(0,)*r;pure=[];shared={}
    for cols,b,inv in zip(chart.columns,chart.biases,chart.inverses):
        check()
        if cols==identity:pure.append(b)
        else:
            A=(*tuple((*v,0) for v in cols),(*b,1))
            inv_bias=sub(zero,apply(inv,b,div,q),q)
            shared[A]=(*tuple((*v,0) for v in inv),(*inv_bias,1))
    if not any(any(v) for v in pure) or not shared:return None
    differences=tuple(tuple(sub(v,e,q) for v,e in zip(A,I)) for A in shared)
    def single_order():
        if len(shared)!=1:return None
        A=next(iter(shared));return _single_modular_order_bound(A,adiv,q,chart.lower_bound,check)
    g=len(differences)
    storage.fits(2*n*n*g*(storage.pointer+getsizeof(q)))
    H=tuple(D[j][i] for i in range(n) for D in differences for j in range(n))
    _,diag,_,_=_modular_reduce(H,n,q,check,columns=n*g)
    image=prod(q//gcd(q,d) for d in diag)
    F=tuple(D[j][i] for D in differences for i in range(n) for j in range(n))
    _,diag,_,_=_modular_reduce(F,n*g,q,check,columns=n)
    generators=sum(q//gcd(q,d)>1 for d in diag)
    upper=1;lower=chart.lower_bound
    for _ in range(generators):
        upper*=image
        if upper>=lower:return single_order()
    seen={I};queue=deque([I]);catalogues=set();progress=ProofProgress(check)
    def catalogue(A):return frozenset(apply(A,(*v,0),adiv,q)[:-1] for v in pure)
    catalogues.add(catalogue(I))
    def bound():
        e=len(catalogues)-1
        if e>=lower.bit_length():return lower
        return len(seen)*(1<<e)
    while queue:
        check();A=queue.popleft()
        for inv in shared.values():
            check();child=tuple(apply(A,v,adiv,q) for v in inv)
            if child in seen:continue
            storage.retain(getsizeof(child)+sum(getsizeof(v)+len(v)*getsizeof(q) for v in child)+4*storage.pointer)
            seen.add(child);queue.append(child);cat=catalogue(child)
            if cat not in catalogues:
                storage.retain(getsizeof(cat)+sum(getsizeof(v)+len(v)*getsizeof(q) for v in cat))
                catalogues.add(cat)
            if len(seen)>upper:raise RuntimeError("MODULAR_SHARED_GROUP_BOUND")
            if bound()>=lower:return single_order()
        progress.advance(g,len(queue)*g)
    if bound()>=lower:return single_order()
    return dict(macro_upper=bound(),group_order_upper=upper,group_elements=len(seen),
                conjugate_catalogues=len(catalogues),difference_image_size=image,quotient_generators=generators)


@optional_proof
def _single_modular_order_bound(A,div,q,lower,check):
    """Annihilator/period certificate, not enumeration of a large group."""
    I=identity_columns(div);n=len(div)
    def compose(U,V):return tuple(apply(U,v,div,q) for v in V)
    def power(k):
        out=I;cur=A
        while k:
            check()
            if k&1:out=compose(out,cur)
            k>>=1
            if k:cur=compose(cur,cur)
        return out
    def receipt(period):
        if 2*period>=lower:return None
        if power(period)!=I:return None
        return dict(macro_upper=2*period,group_order_upper=period,group_elements=None,
                    order_certificate="verified_single_affine_power")
    # The additive exponent is a natural inexpensive first candidate.
    # If it fails, derive an annihilating binomial exponent when A-I
    # is nilpotent on the actual ideal group.
    hit=receipt(q)
    if hit is not None:return hit
    E=tuple(sub(v,e,q) for v,e in zip(A,I));current=E;last=None;k=1;factor=1
    while any(any(v) for v in current):
        check()
        _,diag,_,_=_modular_reduce(tuple(current[j][i] for i in range(n) for j in range(n)),n,q,check)
        size=prod(q//gcd(q,d) for d in diag)
        if size==last:return None # stable nonzero image; not nilpotent
        last=size;factor=lcm(factor,k)
        if 2*q*factor>=lower:return None
        current=compose(E,current);k+=1
    return receipt(q*factor)
