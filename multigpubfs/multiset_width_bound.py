"""Finite arithmetic lower bounds on full products of multiset orbits."""
from math import comb
from sys import getsizeof
from .structural_storage import ProofUnavailable


def narrower_multiset_product(domain,width,storage,*,lease,receipt=None):
    """Is any full multiset product of domain n and total width < W possible?

    True is a purely arithmetic possibility, not a group representation.
    False excludes every narrower full multiset-product chart.
    None defers after spending the stated proof lease.
    """
    if domain<=0 or width<=0:raise ValueError("MULTISET_WIDTH_DOMAIN")
    if domain==1:return width>0
    work=0;radices={};status="DEFERRED"
    def add(k=1):
        nonlocal work
        storage.check()
        if work+k>lease:raise ProofUnavailable("MULTISET_WIDTH_LEASE")
        work+=k
    try:
        # Each unordered multiplicity partition of q yields exactly
        # one multinomial via successive binomial factors. A partial
        # nondivisor cannot become a divisor after multiplication.
        for q in range(2,width):
            stack=[(q,q,1,0)]
            while stack:
                add();left,cap,value,count=stack.pop()
                if not left:
                    if count<2 or value<=1:continue
                    if value==domain:status="POSSIBLE";return True
                    prior=radices.get(value)
                    if prior is None or q<prior:
                        storage.retain(getsizeof(value)+getsizeof(q)+3*storage.pointer)
                        radices[value]=q
                    continue
                for k in range(1,min(left,cap)+1):
                    add();r=value*comb(left,k)
                    if r>domain or domain%r:continue
                    storage.retain(storage.tuple_bytes(4)+storage.pointer)
                    stack.append((left-k,k,r,count+1))
            storage.refresh()
        # A shortest exact positive multiplicative path on divisors
        # gives the arithmetic minimum among acquired factor radices.
        # Width increases at every step; relax in increasing product.
        from heapq import heappush,heappop
        queue=[(0,1)];best={1:0}
        while queue:
            add();cost,product=heappop(queue)
            if best[product]!=cost:continue
            if product==domain:status="POSSIBLE";return True
            for r,w in radices.items():
                add();new=product*r;c=cost+w
                if c>=width or new>domain or domain%new:continue
                if c<best.get(new,width):
                    storage.retain(storage.tuple_bytes(2)+4*storage.pointer)
                    best[new]=c;heappush(queue,(c,new))
        status="EXCLUDED";return False
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:receipt.update(work=work,status=status,radices=len(radices))
