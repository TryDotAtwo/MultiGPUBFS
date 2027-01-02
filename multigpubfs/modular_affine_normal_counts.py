"""Exact finite abelian labelled counts via factored exponential profiles.

For a fixed shared word, the inverse affine map and multiset of
conjugated translation catalogues determine the count. Independent
additive factors need only count their own word lengths in each
catalogue. Multinomial interleaving and repeated-gap compositions
recover every original word, without approximations or complex roots.
"""
from collections import Counter
from math import gcd,prod,comb
from sys import getsizeof

from .incoming_credit import _modular_reduce
from .modular_affine_chart import apply,add,sub,identity_columns
from .structural_storage import ProofStorage,ProofUnavailable,optional_proof


def _retain_add(table,key,value,storage):
    if not value:return
    old=table.get(key)
    if old is None:
        storage.retain(getsizeof(key)+getsizeof(value)+4*storage.pointer+
                       sum(getsizeof(v) for v in key))
        table[key]=value
    else:
        new=old+value
        storage.retain(max(0,getsizeof(new)-getsizeof(old)))
        table[key]=new


def _coordinate_catalogues(gaps,q,storage):
    check=storage.check
    vectors=tuple(dict.fromkeys(v for cat in gaps for v in cat))
    r=len(vectors[0]);n=len(vectors)
    matrix=tuple(v[i] for i in range(r) for v in vectors)
    _,diag,U,_=_modular_reduce(matrix,r,q,check,columns=n,transform=True)
    divisors=tuple(gcd(q,diag[i]) if i<len(diag) else q for i in range(r))
    indices=tuple(i for i,d in enumerate(divisors) if d<q)
    orders=tuple(q//divisors[i] for i in indices)
    def encode(v):
        z=tuple(sum(a*b for a,b in zip(row,v))%q for row in U)
        if any(a%d for a,d in zip(z,divisors)):return None
        return tuple(z[i]//divisors[i] for i in indices)
    encoded={v:encode(v) for v in vectors}
    if any(v is None for v in encoded.values()):raise RuntimeError("MODULAR_COUNT_SUBGROUP")
    # Every translation belongs to exactly one coordinate-support group.
    from .matrix_coupled_layers import _support_groups
    groups=_support_groups(len(orders),
        (tuple(i for i,a in enumerate(v) if a) for v in encoded.values()),check)
    owner={i:j for j,axes in enumerate(groups) for i in axes}
    maps=[[Counter() for _ in gaps] for _ in groups]
    zeros=[0]*len(gaps)
    for j,cat in enumerate(gaps):
        for v in cat:
            check();z=encoded[v]
            axis=next((i for i,x in enumerate(z) if x),None)
            if axis is None:zeros[j]+=1;continue
            k=owner[axis];local=tuple(z[i] for i in groups[k])
            maps[k][j][local]+=1
    blocks=[(axes,tuple(orders[i] for i in axes),tuple(m)) for axes,m in zip(groups,maps)]
    if any(zeros):blocks.append(((),(),tuple(Counter({():w}) if w else Counter() for w in zeros)))
    return encode,orders,tuple(blocks)


def _charge(work,amount,limit):
    work[0]+=amount
    if limit is not None and work[0]>=limit:raise ProofUnavailable


def _local_profiles(target,orders,catalogues,degree,storage,work,limit):
    check=storage.check
    root=(0,)*len(orders);frontier={():{root:1}}
    for stage,cat in enumerate(catalogues):
        check();following={}
        for prefix,states in frontier.items():
            check();remaining=degree-sum(prefix)
            for n in range(remaining+1):
                check();key=(*prefix,n)
                following[key]=states
                storage.retain(getsizeof(key)+getsizeof(states)+4*storage.pointer)
                _charge(work,len(states),limit)
                if n==remaining or not cat:break
                next_states={}
                for x,w in states.items():
                    for v,m in cat.items():
                        check();child=tuple((a+b)%q for a,b,q in zip(x,v,orders))
                        _retain_add(next_states,child,w*m,storage)
                states=next_states
                if not states:break
        frontier=following;storage.refresh()
    return {key:states[target] for key,states in frontier.items() if target in states}


def _combine(a,b,degree,storage,work,limit):
    result={};check=storage.check
    for x,w in a.items():
        for y,v in b.items():
            check();_charge(work,1,limit);out=tuple(i+j for i,j in zip(x,y))
            if sum(out)>degree:continue
            # Words counted locally have already been ordered in each
            # catalogue. Interleave their letters preserving local order.
            weight=w*v*prod(comb(i+j,i) for i,j in zip(x,y))
            _retain_add(result,out,weight,storage)
    return result


def _factored_counts(gaps,residual,q,degree,storage,*,work_limit=None):
    check=storage.check
    if degree==0:return (int(not any(residual)),),1
    encode,orders,blocks=_coordinate_catalogues(gaps,q,storage)
    target=encode(residual)
    if target is None:return (0,)*(degree+1),0
    profiles={(0,)*len(gaps):1};work=[0]
    for axes,local_orders,cats in blocks:
        check()
        local=_local_profiles(tuple(target[i] for i in axes),local_orders,cats,degree,storage,work,work_limit)
        if not local:return (0,)*(degree+1),work[0]
        if work_limit is not None and work[0]+len(profiles)*len(local)>=work_limit:return None
        profiles=_combine(profiles,local,degree,storage,work,work_limit)
        storage.refresh()
    counts=[0]*(degree+1)
    for lengths,weight in profiles.items():
        check()
        # A catalogue occurs in k distinguished gaps. Splitting a
        # concatenated translation word among them chooses a weak
        # composition, preserving original order and all label aliases.
        counts[sum(lengths)]+=weight*prod(comb(n+k-1,k-1) for n,k in zip(lengths,gaps.values()))
    return tuple(counts),work[0]


@optional_proof
def count_modular_normal_words(chart,targets,limit,check,*,require_gain=False):
    if type(limit) is not int or limit<0:raise ValueError("MODULAR_NORMAL_COUNT_LENGTH")
    storage=ProofStorage(check);check=storage.check
    q=chart.modulus;div=chart.divisors;identity=identity_columns(div);zero=(0,)*len(div)
    pure=[];shared=Counter()
    for A,b,inv in zip(chart.columns,chart.biases,chart.inverses):
        check()
        if A==identity:pure.append(b)
        else:shared[inv,sub(zero,apply(inv,b,div,q),q)]+=1
    if not pure or not shared:return None
    goals=[]
    for _,target in targets:
        check()
        try:goals.append(chart.encode(target))
        except ValueError:continue
    root=(identity,zero,((tuple(sorted(pure)),1),))
    current={root:1};counts=[0]*(limit+1);metrics=[];total_work=0
    bound=(limit+1)*chart.domain if require_gain else None
    for h in range(limit+1):
        check();following={};work=0
        for (prefix,offset,gaps),weight in current.items():
            check();work+=1
            if bound is not None and total_work+work>=bound:return None
            for target in goals:
                result=_factored_counts(dict(gaps),add(apply(prefix,target,div,q),offset,q),
                                        q,limit-h,ProofStorage(check),work_limit=None if bound is None else bound-total_work-work)
                if result is None:return None
                values,used=result;work+=used
                for t,count in enumerate(values):counts[h+t]+=weight*count
            if h==limit:continue
            for (inv,bias),aliases in shared.items():
                check();cols=tuple(apply(prefix,v,div,q) for v in inv)
                new_offset=add(offset,apply(prefix,bias,div,q),q)
                cat=tuple(sorted(apply(cols,v,div,q) for v in pure))
                multiset=dict(gaps);multiset[cat]=multiset.get(cat,0)+1
                child=cols,new_offset,tuple(sorted(multiset.items()))
                if child not in following:
                    storage.retain(sum(getsizeof(v)+sum(map(getsizeof,v)) for v in cols)+
                        sum(getsizeof(cat)+sum(getsizeof(v)+sum(map(getsizeof,v)) for v in cat)
                            for cat,_ in child[2]))
                _retain_add(following,child,weight*aliases,storage)
        total_work+=work
        if bound is not None and total_work>=bound:return None
        metrics.append((h,len(current),work))
        current=following;storage.refresh()
    return tuple(counts),tuple(metrics)
