"""Mathematical incoming-edge caps for exact history retirement.

Caps count labeled edge occurrences, not distinct predecessors. They
may overestimate the reachable domain; zero-credit retirement remains
sound, but an overestimate may prevent retirement. No native backend
is selected by this certificate alone.
"""
from dataclasses import dataclass
from math import gcd
from sys import getsizeof
from .structural_storage import ProofStorage,ProofUnavailable
from .row_multiset_quotient import _bounded_power

_WORD=1<<64
_SIGN=1<<63


def _bezout(a,b):
    old_r,r=a,b
    old_s,s=1,0
    old_t,t=0,1
    while r:
        q=old_r//r
        old_r,r=r,old_r-q*r
        old_s,s=s,old_s-q*s
        old_t,t=t,old_t-q*t
    return old_r,old_s,old_t


def _modular_reduce(matrix,n,modulus,check=None,*,limit=None,transform=False,
                    columns=None,basis=False,column_transform=False):
    """Rectangular diagonalization with optional left map and inverse.

    column_transform additionally returns V with U A V = D. The legacy
    four-field return and work remain unchanged when it is not requested.

    Only invertible row and column operations are used. Smith ordering
    is unnecessary for the image or kernel. A positive pivot strictly
    decreases on every non-divisible elimination.
    """
    c=n if columns is None else columns
    if modulus<1 or n<0 or c<0 or len(matrix)!=n*c:
        raise ValueError("CREDIT_KERNEL_SHAPE")
    tick=check if check is not None else lambda:None
    storage=ProofStorage(check)
    storage.fits(n*(storage.tuple_bytes(c)+c*getsizeof(modulus))+
                 (int(transform)+int(basis))*n*(storage.tuple_bytes(n)+n*getsizeof(modulus))+
                 int(column_transform)*(2*c*(storage.tuple_bytes(c)+c*getsizeof(modulus))+
                     int(transform)*n*storage.tuple_bytes(n)))
    a=[[matrix[i*c+j]%modulus for j in range(c)] for i in range(n)]
    u=[[int(i==j) for j in range(n)] for i in range(n)] if transform else None
    w=[[int(i==j) for j in range(n)] for i in range(n)] if basis else None
    v=[[int(i==j) for j in range(c)] for i in range(c)] if column_transform else None
    diagonal=[]
    result=1
    for k in range(min(n,c)):
        tick()
        pivot=next(((i,j) for i in range(k,n) for j in range(k,c) if a[i][j]),None)
        if pivot is None:
            break
        i,j=pivot
        a[k],a[i]=a[i],a[k]
        if u is not None:u[k],u[i]=u[i],u[k]
        if w is not None:
            for row in w:row[k],row[i]=row[i],row[k]
        for row in a:
            row[k],row[j]=row[j],row[k]
        if v is not None:
            for row in v:row[k],row[j]=row[j],row[k]
        while True:
            tick()
            for i in range(k+1,n):
                b,p=a[i][k],a[k][k]
                if not b:
                    continue
                if b%p==0:
                    quotient=b//p
                    a[i]=[(x-quotient*y)%modulus for x,y in zip(a[i],a[k])]
                    if u is not None:u[i]=[(x-quotient*y)%modulus for x,y in zip(u[i],u[k])]
                    if w is not None:
                        for row in w:row[k]=(row[k]+quotient*row[i])%modulus
                else:
                    g,s,t=_bezout(p,b)
                    old,new=a[k],a[i]
                    a[k]=[(s*x+t*y)%modulus for x,y in zip(old,new)]
                    a[i]=[((-b//g)*x+(p//g)*y)%modulus for x,y in zip(old,new)]
                    if u is not None:
                        old,new=u[k],u[i]
                        u[k]=[(s*x+t*y)%modulus for x,y in zip(old,new)]
                        u[i]=[((-b//g)*x+(p//g)*y)%modulus for x,y in zip(old,new)]
                    if w is not None:
                        for row in w:
                            x,y=row[k],row[i]
                            row[k]=((p//g)*x+(b//g)*y)%modulus
                            row[i]=(-t*x+s*y)%modulus
            reduced=False
            for j in range(k+1,c):
                b,p=a[k][j],a[k][k]
                if not b:
                    continue
                if b%p==0:
                    quotient=b//p
                    for row in a:
                        row[j]=(row[j]-quotient*row[k])%modulus
                    if v is not None:
                        for row in v:row[j]=(row[j]-quotient*row[k])%modulus
                else:
                    g,s,t=_bezout(p,b)
                    for row in a:
                        x,y=row[k],row[j]
                        row[k]=(s*x+t*y)%modulus
                        row[j]=((-b//g)*x+(p//g)*y)%modulus
                    if v is not None:
                        for row in v:
                            x,y=row[k],row[j]
                            row[k]=(s*x+t*y)%modulus
                            row[j]=((-b//g)*x+(p//g)*y)%modulus
                    reduced=True
                    break
            if not reduced:
                break
        diagonal.append(a[k][k])
        result*=gcd(a[k][k],modulus)
        if limit is not None and result>limit:
            return (limit+1,(),None,None,None) if column_transform else (limit+1,(),None,None)
    pivots=len(diagonal)
    free=c-pivots
    result=result*modulus**free if limit is None else _mul(result,_bounded_power(modulus,free,limit),limit)
    diagonal.extend([0]*(n-pivots))
    out=(result,tuple(diagonal),None if u is None else tuple(tuple(row) for row in u),
            None if w is None else tuple(tuple(row) for row in w))
    return (*out,tuple(tuple(row) for row in v)) if v is not None else out


def modular_kernel_size(matrix,n,modulus,check=None,*,limit=None):
    """Exact kernel cardinality, or a counter-cap saturation sentinel."""
    return _modular_reduce(matrix,n,modulus,check,limit=limit)[0]


def _mul(a,b,limit):
    return min(limit+1,a*b)


def _no_wrap(matrix,n,maximum):
    for i in range(n):
        row=matrix[i*n:(i+1)*n]
        lower=sum(min(0,a*(maximum-1)) for a in row)
        upper=sum(max(0,a*(maximum-1)) for a in row)
        if lower<-_SIGN or upper>=_SIGN:
            return False
    return True


@dataclass(frozen=True)
class IncomingCreditCertificate:
    upper: int | None
    per_label: tuple
    modes: tuple
    exceptional_root_edges: int
    counter_bits: int | None
    all_labels_examined: bool=True


def incoming_credit_cap(graph,check=None,*,max_counter=_WORD-1):
    """Safe uniform cap on incoming occurrences from the reachable domain.

    None means the given counter representation cannot certify a bound,
    not that retirement is impossible. Duplicate generator labels remain
    separate. The source root outside the post-action domain contributes
    at most one additional occurrence per label.
    """
    if max_counter<0:
        raise ValueError("CREDIT_COUNTER_LIMIT")
    tick=check if check is not None else lambda:None
    action=graph._data["action"]
    generators=action["generators"]
    if action["kind"]=="permutation":
        cap=len(generators)
        return IncomingCreditCertificate(cap if cap<=max_counter else None,
            tuple(1 for _ in generators),("bijection",)*len(generators),0,
            cap.bit_length() if cap<=max_counter else None)
    n,m=action["rows"],action["cols"]
    full_word=any(g["modulo"]==0 for g in generators)
    maximum=_WORD if full_word else max(g["modulo"] for g in generators)
    exceptional=0 if full_word or all(0<=x<maximum for x in graph.start) else len(generators)
    source_domain=_bounded_power(maximum,n*m,max_counter)
    caps,modes=[],[]
    kernels={}
    storage=ProofStorage(check)
    total=exceptional
    for g in generators:
        tick()
        mod,a=g["modulo"],tuple(g["matrix"])
        if not mod:
            ring=_WORD
            multiplicity=1
            mode="word_ring"
        elif _WORD%mod==0 or (not full_word and _no_wrap(a,n,maximum)):
            ring=mod
            multiplicity=(maximum+mod-1)//mod
            mode="linear_residue"
        else:
            ring=_WORD
            multiplicity=(_WORD+mod-1)//mod
            mode="wrapped_output_fibers"
        key=a,ring
        kernel=kernels.get(key)
        if kernel is None:
            kernel=modular_kernel_size(a,n,ring,tick,limit=max_counter)
            try:
                storage.retain(getsizeof(a)+getsizeof(key)+getsizeof(kernel))
                kernels[key]=kernel
            except (ProofUnavailable,MemoryError):
                # Optional duplicate-operator reuse is not a certificate
                # prerequisite. Current exact kernel result stays usable.
                pass
        cap=_bounded_power(kernel,m,max_counter)
        cap=_mul(cap,_bounded_power(multiplicity,n*m,max_counter),max_counter)
        caps.append(min(source_domain,cap))
        modes.append(mode)
        total+=caps[-1]
        if total>max_counter:
            return IncomingCreditCertificate(None,tuple(caps),tuple(modes),exceptional,None,
                                             len(caps)==len(generators))
    return IncomingCreditCertificate(total,tuple(caps),tuple(modes),exceptional,total.bit_length())
