"""Reachable subgroup certificates for checked rooted affine product charts.

The chart contract (labelled closure and injective decoding) is verified by
the caller. No full reachability is inferred from the affine box alone.
"""
from dataclasses import dataclass
from math import gcd,lcm,prod
from time import monotonic
from struct import unpack_from
from sys import getsizeof
from .structural_storage import ProofStorage,ProofUnavailable,optional_proof
from .incoming_credit import _modular_reduce
from .incoming_image_credit import ResidueImage


@dataclass(frozen=True)
class TranslationBound:
    count:int
    mode:str
    exact_orbit:bool=False

    def proof(self):
        return dict(kind="rooted-translation-subgroup-v1",mode=self.mode,
                    lower_bound=self.count,exact_orbit=self.exact_orbit)


def rooted_translation_bound(q,divisors,labels,check=lambda:None,*,mode=None,verify_closure=None):
    """Certified positive translation subgroup, optionally the complete orbit.

    A delta label is a translation on the ideal box iff each D_ij*d_j
    vanishes mod q. The biases generate a finite additive subgroup H:
    inverse translations are positive powers. Axis translations first
    give a cheap exact subgroup A. For the correlated quotient H/A,
    only nonzero quotient coordinates need diagonalization.

    H equals the entire reachable orbit if every labelled affine map
    preserves H. Check its bias and linear delta on generators of H,
    not on the exponentially large set of its members.
    """
    r=len(divisors)
    if mode not in (None,"axis","subgroup") or not 2<=q or any(type(d)!=int or d<1 or q%d for d in divisors):
        raise ValueError("ROOTED_TRANSLATION_SHAPE")
    storage=ProofStorage(check)
    storage.fits(2*r*(getsizeof(q)+storage.pointer))
    axis=[q]*r;coarse=[q]*r;correlated=[];others=[]
    for rows in labels:
        check();translation=True;previous=-1
        for i,b,terms in rows:
            if (type(i)!=int or type(b)!=int or not previous<i<r or not 0<=b<q or b%divisors[i]):
                raise ValueError("ROOTED_TRANSLATION_LABEL")
            previous=i;last=-1
            for j,a in terms:
                if (type(j)!=int or type(a)!=int or not last<j<r or not 0<a<q
                        or (a*divisors[j])%divisors[i]):
                    raise ValueError("ROOTED_TRANSLATION_LABEL")
                last=j
                if a*divisors[j]%q:translation=False
        if not translation:
            storage.retain(2*storage.pointer);others.append(rows);continue
        bias=tuple((i,b) for i,b,_ in rows if b)
        for i,b in bias:coarse[i]=gcd(coarse[i],b)
        if len(bias)==1:
            i,b=bias[0];axis[i]=gcd(axis[i],b)
        elif len(bias)>1:
            storage.retain(getsizeof(bias)+len(bias)*(getsizeof((0,0))+storage.pointer))
            correlated.append(bias)
    axes=prod(q//d for d in axis);box=prod(q//d for d in divisors)
    if axes>box or any(a%d for a,d in zip(axis,divisors)):
        raise ValueError("ROOTED_TRANSLATION_BOX")
    simple=TranslationBound(axes,"axis",axes==box)
    if mode=="axis":return simple
    if axes==box:return TranslationBound(axes,"subgroup",True)
    # In R/a_iR (residues mod a_i), one correlated generator has order
    # lcm_i(a_i/gcd(a_i,b_i)). Product orders upper-bound the subgroup.
    ceiling=axes;active=[]
    for bias in correlated:
        check();order=lcm(*(axis[i]//gcd(axis[i],b) for i,b in bias))
        if order>1:
            active.append(bias);ceiling=min(box,ceiling*order)
    # A bias outside even the product of all translation-coordinate
    # ideals proves nonclosure. Otherwise an exact smaller orbit could
    # change admission even below the scalar-u64 boundary.
    possible_closed=all(b%coarse[i]==0 for rows in others for i,b,_ in rows)
    if mode is None and active and not (possible_closed or ceiling==box or axes<1<<64<=ceiling):
        return simple
    if not active:
        count=axes;positions=();image=None
    else:
        try:
            # Embed each quotient digit z mod a_i into the q-ring by
            # multiplication by q/a_i. This is an injective homomorphism.
            positions=tuple(sorted({i for b in active for i,x in b if x%axis[i]}))
            n=len(positions);m=len(active)
            storage.fits(n*m*(getsizeof(q)+storage.pointer)+(m+n)*getsizeof({0:0}))
            rows=[{} for _ in positions];index={i:j for j,i in enumerate(positions)}
            for k,bias in enumerate(active):
                check()
                for i,b in bias:
                    if i in index and b%axis[i]:rows[index[i]][k]=(q//axis[i])*b%q
            matrix=tuple(row.get(k,0) for row in rows for k in range(m))
            # A left map is useful only for possible closure membership.
            transform=bool(others and possible_closed and verify_closure is not False)
            _,diagonal,u,_=_modular_reduce(matrix,n,q,check,columns=m,transform=transform)
            count=axes*prod(q//gcd(q,d) for d in diagonal)
            if not axes<=count<=ceiling:raise ValueError("ROOTED_TRANSLATION_BOUND")
            image=ResidueImage.from_reduction(n,q,diagonal,u,check) if transform else None
        except (ProofUnavailable,MemoryError):
            if mode=="subgroup":raise
            return simple
    result=TranslationBound(count,"subgroup",count==box)
    if result.exact_orbit or verify_closure is False:return result
    if not others:return TranslationBound(count,"subgroup",True)
    if not possible_closed:return result
    # Every generator of H is either from the axis subgroup or a
    # correlated translation bias. The quotient constraints test all
    # remaining coordinates and all nonzero correlated residues exactly.
    pset=set(positions)
    def member(sparse):
        if any(v%axis[i] for i,v in sparse.items() if i not in pset):return False
        return image is None or image.contains(tuple((q//axis[i])*sparse.get(i,0)%q for i in positions),1,check)
    try:
        for label in others:
            check()
            if not member({i:b for i,b,_ in label if b}):return result
            storage.fits(sum(len(terms) for _,_,terms in label)*(getsizeof({0:0})+2*getsizeof(q)))
            columns={}
            for i,_,terms in label:
                for j,a in terms:
                    v=a*axis[j]%q
                    if v:columns.setdefault(j,{})[i]=v
            if any(not member(col) for col in columns.values()):return result
            for bias in active:
                check();x=dict(bias);out={}
                for i,_,terms in label:
                    v=sum(a*x.get(j,0) for j,a in terms)%q
                    if v:out[i]=v
                if not member(out):return result
        return TranslationBound(count,"subgroup",True)
    except (ProofUnavailable,MemoryError):
        if verify_closure is True:raise
        return result


def adaptive_rooted_translation_bound(q,divisors,labels,check=lambda:None,*,mode=None,verify_closure=None):
    """Reuse the inexpensive direct subgroup before asking for conjugates.

    Explicit historical modes retain their original evaluation semantics.
    A normal-mode archive is recomputed as the same exact proof, not
    silently replaced by a different admission decision.
    """
    from .rooted_normal_translation import normal_translation_bound
    if mode=="normal":
        result=normal_translation_bound(q,divisors,labels,check)
        if result is None:raise ValueError("NORMAL_TRANSLATION_NO_WITNESS")
        return TranslationBound(result[0],"normal",result[1])
    base=rooted_translation_bound(q,divisors,labels,check,mode=mode,verify_closure=verify_closure)
    if mode is not None or base.exact_orbit:return base
    try:result=normal_translation_bound(q,divisors,labels,check)
    except (ProofUnavailable,MemoryError):return base
    if result is None:return base
    count,exact=result
    if exact and count<base.count:raise ValueError("NORMAL_TRANSLATION_BOUND")
    return TranslationBound(count,"normal",exact) if count>base.count or exact else base


@optional_proof
def packed_translation_bound(proof,deadline=None):
    """A generic zero-root affine orbit certificate from an existing packed proof.

    The complete proof, including its graph binding and physical decoding,
    was independently acquired by the packed-coordinate compiler. This
    function does not repeat discovery or assume that every box is reached.
    """
    from .affine_packed import validate_certificate
    def check():
        if deadline is not None and monotonic()>=deadline:raise ProofUnavailable("TRANSLATION_PROOF_DEADLINE")
    if not isinstance(proof,dict) or proof.get("schema") not in (1,2,3,4,5):return None
    if proof.get("domain_kind") not in ("closed-modular-box","invariant-affine-hull","closed-ideal-box"):return None
    q,r=proof.get("prime"),proof.get("rank_digits")
    if type(q)!=int or type(r)!=int or not 2<=q or not 0<=r:return None
    storage=ProofStorage(check)
    cell=getsizeof((0,0,0))+getsizeof(q)*3+4*storage.pointer
    if proof["schema"] in (2,3,4,5):
        raw_hex=proof.get("rooted_program");w=proof.get("original_elements")
        if not isinstance(raw_hex,str) or type(w)!=int or w<r:return None
        storage.fits(len(raw_hex)//8*cell+len(raw_hex)*2)
        if not validate_certificate(proof):return None
        raw=bytes.fromhex(raw_hex)
        at=4*(w+(w if proof["schema"] in (3,5) else r))
        def read():
            nonlocal at
            x=unpack_from("<I",raw,at)[0];at+=4;return x
        labels=[]
        for _ in proof["original_generators"]:
            check();rows=[]
            for _ in range(read()):
                i,b,k=read(),read(),read()
                rows.append((i,b,tuple((read(),read()) for _ in range(k))))
            labels.append(tuple(rows))
        if at!=len(raw):return None
    else:
        maps,biases=proof.get("move_linear"),proof.get("move_deltas")
        if not isinstance(maps,list) or not isinstance(biases,list):return None
        storage.fits(len(maps)*(r*r+r)*cell)
        if not validate_certificate(proof) or len(maps)!=len(biases):return None
        labels=[]
        for matrix,bias in zip(maps,biases):
            check()
            if len(matrix)!=r or len(bias)!=r:return None
            rows=[]
            for i,(row,b) in enumerate(zip(matrix,bias)):
                check()
                if len(row)!=r:return None
                terms=tuple((j,(v-int(i==j))%q) for j,v in enumerate(row) if (v-int(i==j))%q)
                if b or terms:rows.append((i,b,terms))
            labels.append(tuple(rows))
    return adaptive_rooted_translation_bound(q,tuple(proof.get("digit_divisors",[1]*r)),labels,check)
