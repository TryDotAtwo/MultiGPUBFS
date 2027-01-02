"""Least coordinate-wise ideal box and exact variable-width residue keys.

The label contract is the actual checked rooted affine delta program; no
orbit equality to the ideal box is inferred.
"""
from collections import deque
from dataclasses import dataclass
from math import gcd,prod
from time import monotonic
from struct import unpack_from
from sys import getsizeof
from .structural_storage import ProofStorage,ProofUnavailable


@dataclass(frozen=True)
class IdealKey:
    modulus:int
    divisors:tuple
    offsets:tuple

    @property
    def bits(self):return self.offsets[-1]

    @property
    def key_bytes(self):return max(1,(self.bits+7)//8)

    @property
    def box_size(self):return prod(self.modulus//d for d in self.divisors)

    def pack(self,z):
        if len(z)!=len(self.divisors):raise ValueError("ROOTED_IDEAL_KEY")
        key=0
        for x,d,at in zip(z,self.divisors,self.offsets):
            if type(x)!=int or not 0<=x<self.modulus or x%d:raise ValueError("ROOTED_IDEAL_KEY")
            key|=(x//d)<<at
        return key.to_bytes(self.key_bytes,"little")

    def unpack(self,key):
        if len(key)!=self.key_bytes:raise ValueError("ROOTED_IDEAL_KEY")
        value=int.from_bytes(key,"little")
        if value>>self.bits:raise ValueError("ROOTED_IDEAL_KEY")
        z=[]
        for d,a,b in zip(self.divisors,self.offsets,self.offsets[1:]):
            x=(value>>a)&((1<<(b-a))-1)
            if x>=self.modulus//d:raise ValueError("ROOTED_IDEAL_KEY")
            z.append(x*d)
        return tuple(z)


def least_ideal_key(q,r,labels,check=lambda:None):
    """Exactly the least closed rooted Cartesian product of ring ideals."""
    if type(q)!=int or q<2 or type(r)!=int or r<0:raise ValueError("ROOTED_IDEAL_SHAPE")
    storage=ProofStorage(check);storage.fits(r*(getsizeof([])+getsizeof(q)+4*storage.pointer))
    div=[q]*r;out=[[] for _ in range(r)]
    for rows in labels:
        check();previous=-1
        for i,b,terms in rows:
            if not previous<i<r or not 0<=b<q:raise ValueError("ROOTED_IDEAL_SHAPE")
            previous=i;div[i]=gcd(div[i],b);last=-1
            for j,a in terms:
                if not last<j<r or not 0<a<q:raise ValueError("ROOTED_IDEAL_SHAPE")
                last=j
                if i!=j:
                    storage.retain(getsizeof((0,0))+2*getsizeof(q)+2*storage.pointer);out[j].append((i,a))
    pending={i for i,d in enumerate(div) if d<q};queue=deque(sorted(pending))
    while queue:
        check();j=queue.popleft();pending.remove(j)
        for i,a in out[j]:
            new=gcd(div[i],a*div[j])
            if new!=div[i]:
                div[i]=new
                if i not in pending:pending.add(i);queue.append(i)
    offsets=[0]
    for d in div:offsets.append(offsets[-1]+(q//d-1).bit_length())
    return IdealKey(q,tuple(div),tuple(offsets))


def idealize_rooted_certificate(proof,deadline=None):
    from .affine_packed import program_digest
    from .rooted_sparse_packed import compact_shape
    def check():
        if deadline is not None and monotonic()>=deadline:raise ProofUnavailable("ROOTED_IDEAL_DEADLINE")
    if proof.get("schema") not in (2,3):return None
    compact_shape(proof)
    q,r,w=proof["prime"],proof["rank_digits"],proof["original_elements"]
    storage=ProofStorage(check);storage.fits(len(proof["rooted_program"])//2)
    raw=bytes.fromhex(proof["rooted_program"]);at=4*(w+(r if proof["schema"]==2 else w))
    def read():
        nonlocal at
        x=unpack_from("<I",raw,at)[0];at+=4;return x
    def labels():
        for _ in proof["original_generators"]:
            check();rows=[]
            for _ in range(read()):
                i,b,k=read(),read(),read()
                rows.append((i,b,tuple((read(),read()) for _ in range(k))))
            yield rows
        if at!=len(raw):raise ValueError("ROOTED_IDEAL_SHAPE")
    key=least_ideal_key(q,r,labels(),check)
    if key.key_bytes>=proof["key_bytes"]:return None
    out=dict(proof,schema=proof["schema"]+2,
        adapter="matrix-rooted-ideal" if proof["schema"]==2 else "matrix-rooted-synchrony-ideal",
        packing="le-variable-ideal-bits-v1",domain_kind="closed-ideal-box",key_bytes=key.key_bytes,
        digit_divisors=list(key.divisors))
    out["program_digest"]=program_digest(out)
    return out
