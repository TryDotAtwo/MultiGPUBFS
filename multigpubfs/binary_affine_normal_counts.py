"""Exact labelled word counts for general invertible shared affine maps.

For h shared labels, root-conjugate the translation alphabet in every
gap. In the GF(2) group algebra the gap resolvent is (1-z A_j)^-1.
Fourier characters diagonalize each translation operator. The signed
character distribution can be convolved over independent support
components instead of enumerating the full translation group.
"""
from collections import Counter
from dataclasses import dataclass
from math import prod
from sys import getsizeof

from .binary_affine_normal_nearest import _apply,_inverse
from .structural_storage import ProofStorage,ProofProgress,optional_proof


def _basis(vectors,check):
    rows={};rank=0
    for value in vectors:
        check()
        while value:
            check()
            p=value.bit_length()-1
            if p not in rows:
                rows[p]=(value,1<<rank);rank+=1;break
            v,c=rows[p];value^=v
    def encode(value):
        coeff=0
        while value:
            p=value.bit_length()-1
            if p not in rows:raise ValueError("OUTSIDE_TRANSLATION_SPAN")
            v,c=rows[p];value^=v;coeff^=c
        return coeff
    return rank,encode


def _components(rank,vectors,check):
    parent=list(range(rank))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for vector in vectors:
        check()
        if not vector:continue
        first=(vector&-vector).bit_length()-1;vector^=1<<first
        while vector:
            bit=vector&-vector;parent[root(bit.bit_length()-1)]=root(first);vector^=bit
    groups={}
    for i in range(rank):groups.setdefault(root(i),[]).append(i)
    return tuple(tuple(v) for v in groups.values())


def _local_mask(value,axes):
    return sum(((value>>j)&1)<<i for i,j in enumerate(axes))


def _add(table,key,value,storage):
    if not value:return
    if key not in table:
        storage.retain(getsizeof(key)+sum(getsizeof(x) for x in key)+getsizeof(value)+4*storage.pointer)
    old=table.get(key,0);new=old+value
    if key in table:storage.retain(max(0,getsizeof(new)-getsizeof(old)))
    table[key]=new


def _coefficients(signature,multiplicities,degree,storage):
    """Complete homogeneous polynomials from exact Newton recurrence."""
    check=storage.check;storage.fits(2*(degree+1)*(storage.pointer+getsizeof(0)))
    powers=[0]*(degree+1)
    for value,count in zip(signature,multiplicities):
        check();p=1
        for i in range(1,degree+1):
            check();p*=value;powers[i]+=count*p
    h=[1]
    for i in range(1,degree+1):
        check();value,residue=divmod(sum(powers[j]*h[i-j] for j in range(1,i+1)),i)
        if residue:raise RuntimeError("BINARY_NORMAL_NEWTON_RECURRENCE")
        h.append(value)
    return h


@dataclass(frozen=True)
class _CharacterPlan:
    rank:int
    encode:object
    groups:tuple
    alphabets:tuple
    constants:tuple
    gap_counts:tuple
    character_work:int
    signature_upper:int

    def counts(self,residual,degree,storage):
        check=storage.check
        try:target=self.encode(residual)
        except ValueError:return (0,)*(degree+1)
        signatures={self.constants:1};progress=ProofProgress(check)
        for number,(axes,alphabet) in enumerate(zip(self.groups,self.alphabets)):
            local_target=_local_mask(target,axes);distribution={}
            size=1<<len(axes)
            for chi in range(size):
                check()
                signature=tuple(sum(weight*(-1 if (chi&v).bit_count()&1 else 1) for v,weight in stage)
                                for stage in alphabet)
                _add(distribution,signature,-1 if (chi&local_target).bit_count()&1 else 1,storage)
                progress.advance(1,size-chi-1)
            distribution={k:v for k,v in distribution.items() if v}
            child={}
            for a,w in signatures.items():
                for b,z in distribution.items():
                    check();_add(child,tuple(x+y for x,y in zip(a,b)),w*z,storage)
            signatures={k:v for k,v in child.items() if v};storage.refresh()
        storage.fits((degree+1)*(storage.pointer+getsizeof(0)))
        total=[0]*(degree+1)
        for sig,w in signatures.items():
            check()
            for t,v in enumerate(_coefficients(sig,self.gap_counts,degree,storage)):
                total[t]+=w*v
        counts=[]
        for value in total:
            count,remainder=divmod(value,1<<self.rank)
            if remainder or count<0:raise RuntimeError("BINARY_NORMAL_FOURIER_COUNT")
            counts.append(count)
        return tuple(counts)



@optional_proof
def _character_plan(gaps,check,require_gain=False):
    storage=ProofStorage(check);check=storage.check
    catalogues=tuple(gaps);multiplicities=tuple(gaps.values())
    rank,encode=_basis((v for cat in catalogues for v in cat),check)
    encoded=tuple(Counter(encode(v) for v in cat) for cat in catalogues)
    groups=_components(rank,(v for row in encoded for v in row),check)
    alphabets=[]
    for axes in groups:
        check();support=sum(1<<j for j in axes)
        alphabets.append(tuple(tuple((_local_mask(v,axes),c) for v,c in row.items() if v&support)
                               for row in encoded))
    constants=tuple(row.get(0,0) for row in encoded)
    character_work=sum(1<<len(axes) for axes in groups)
    signature_upper=prod(sum(c for v,c in row.items() if v)+1 for row in encoded)
    if require_gain and character_work+signature_upper>=1<<rank:return None
    return _CharacterPlan(rank,encode,groups,tuple(alphabets),constants,multiplicities,character_work,signature_upper)


@optional_proof
def count_binary_normal_words(chart,targets,limit,check,*,require_gain=False):
    """All lengths 0..limit, keeping all original label multiplicities.

    For arbitrary shared sequences, the inverse affine transform and
    multiset of conjugated gap catalogues determine the entire count.
    At each shared depth combine weights of identical macro states.
    """
    if type(limit) is not int or limit<0:raise ValueError("BINARY_NORMAL_COUNT_LENGTH")
    storage=ProofStorage(check);check=storage.check
    storage.fits((limit+1)*(storage.pointer+getsizeof(0)))
    r=chart.bits;identity=tuple(1<<j for j in range(r));pure=[];shared=Counter()
    for cols,bias in zip(chart.columns,chart.biases):
        check()
        if cols==identity:pure.append(bias)
        else:shared[cols,bias]+=1
    if not any(pure) or not shared:return None
    inverses=[]
    for (A,b),aliases in shared.items():
        check();inv=_inverse(A,check)
        if inv is None:return None
        inverses.append((inv,_apply(inv,b),aliases))
    goals=[]
    for i,target in targets:
        check()
        try:row=chart.encode(target)
        except ValueError:continue
        goals.append((i,sum(v<<j for j,v in enumerate(row[:-1]))))
    counts=[0]*(limit+1);metrics=[]
    root=(identity,0,((tuple(sorted(pure)),1),));current={root:1}
    progress=ProofProgress(check);structural_rows=0
    def retain(key,weight):
        cols,offset,gaps=key
        storage.retain(getsizeof(key)+getsizeof(cols)+getsizeof(gaps)+getsizeof(weight)+
                       sum(getsizeof(v) for v in cols)+sum(getsizeof(cat)+getsizeof(n)+
                       sum(getsizeof(v) for v in cat) for cat,n in gaps)+8*storage.pointer)
    retain(root,1)
    for h in range(limit+1):
        check();following={};max_rank=max_work=max_signature=0
        for (prefix,offset,gaps),weight in current.items():
            check();plan=_character_plan(dict(gaps),check,require_gain=require_gain)
            if plan is None:return None
            max_rank=max(max_rank,plan.rank);max_work=max(max_work,plan.character_work)
            max_signature=max(max_signature,plan.signature_upper)
            structural_rows+=(plan.character_work+plan.signature_upper)*max(1,len(goals))
            # The optional factored proposal must keep a strict row
            # advantage over the full finite-state length table.
            # This is a structural comparison, not a timing bound.
            if require_gain and structural_rows>=(limit+1)*(1<<r):return None
            for _,target in goals:
                residual=_apply(prefix,target)^offset
                values=plan.counts(residual,limit-h,ProofStorage(check))
                for t,count in enumerate(values):check();counts[h+t]+=weight*count
            if h>=limit:continue
            for inv,inv_bias,aliases in inverses:
                check()
                cols=tuple(_apply(prefix,v) for v in inv)
                bias=offset^_apply(prefix,inv_bias)
                catalogue=tuple(sorted(_apply(cols,v) for v in pure))
                multiset=dict(gaps);multiset[catalogue]=multiset.get(catalogue,0)+1
                child=cols,bias,tuple(sorted(multiset.items()))
                add=weight*aliases
                if child not in following:retain(child,add);following[child]=add
                else:
                    old=following[child];new=old+add
                    storage.retain(max(0,getsizeof(new)-getsizeof(old)));following[child]=new
            progress.advance(len(inverses),len(following)*len(inverses))
        metrics.append((h,max_rank,max_work,max_signature,len(current)))
        current=following;storage.refresh()
    return tuple(counts),tuple(metrics)
