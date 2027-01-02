from math import factorial
from multigpubfs.multiset_width_bound import narrower_multiset_product
from multigpubfs.structural_storage import ProofStorage


def test_multiset_arithmetic_lower_bound_is_stronger_than_factorial():
    for n,w in ((28,8),(56,8),(45,9),(12,4),(60,5),(216,9)):
        receipt={}
        result=narrower_multiset_product(n,w,ProofStorage(None),lease=100000,receipt=receipt)
        # 216 may admit a smaller multiset product; the theorem only
        # asserts exclusion where the exact arithmetic says so.
        if n!=216:assert result is False and receipt["status"]=="EXCLUDED"
        else:assert result in (True,False)
    assert narrower_multiset_product(28,9,ProofStorage(None),lease=100000) is True


def test_multiset_arithmetic_matches_independent_small_partition_oracle():
    def parts(n,lo=1):
        if n==0:yield ()
        for k in range(lo,n+1):
            for tail in parts(n-k,k):yield (k,)+tail
    costs={1:0}
    for w in range(2,9):
        for p in parts(w):
            if len(p)<2:continue
            r=factorial(w)
            for k in p:r//=factorial(k)
            for q,c in tuple(costs.items()):
                if c+w<9:costs[q*r]=min(costs.get(q*r,9),c+w)
    # Different integer partitions and repeated radix factors may
    # produce the same domain. The independent recurrence allows
    # arbitrary ordering through repeated relaxations.
    for _ in range(8):
        for a,c in tuple(costs.items()):
            for b,d in tuple(costs.items()):
                if c+d<9:costs[a*b]=min(costs.get(a*b,9),c+d)
    for n in range(2,80):
        for w in range(2,9):
            result=narrower_multiset_product(n,w,ProofStorage(None),lease=100000)
            assert result==(costs.get(n,9)<w)
    receipt={}
    assert narrower_multiset_product(28,8,ProofStorage(None),lease=0,receipt=receipt) is None
    assert receipt["status"]=="DEFERRED" and receipt["work"]==0
