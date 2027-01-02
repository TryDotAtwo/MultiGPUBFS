"""Certified order upper bounds for arbitrary invertible GF(2) linear maps.

Use cyclic Krylov vector minimal polynomials, then square-free radical
and distinct-degree decomposition. No enumeration of a potentially
enormous cyclic matrix orbit is required.
"""
from math import lcm
from sys import getsizeof
from .structural_storage import ProofStorage,optional_proof
from .binary_affine_normal_nearest import _apply


def _divmod(a,b):
    if not b:raise ZeroDivisionError
    q=0
    while a.bit_length()>=b.bit_length():
        shift=a.bit_length()-b.bit_length();q^=1<<shift;a^=b<<shift
    return q,a


def _mod(a,b):return _divmod(a,b)[1]


def _mul(a,b):
    out=0
    while b:
        bit=b&-b;out^=a<<(bit.bit_length()-1);b^=bit
    return out


def _gcd(a,b):
    while b:a,b=b,_mod(a,b)
    return a


def _lcm(a,b):
    q,r=_divmod(a,_gcd(a,b))
    if r:raise RuntimeError("BINARY_POLYNOMIAL_LCM")
    return _mul(q,b)


def _square(a):
    out=0
    while a:
        bit=a&-a;out|=1<<(2*(bit.bit_length()-1));a^=bit
    return out


def _sqrt(a):
    out=0
    while a:
        bit=a&-a;k=bit.bit_length()-1
        if k&1:raise RuntimeError("BINARY_POLYNOMIAL_SQRT")
        out|=1<<(k//2);a^=bit
    return out


def _derivative(a):
    d=0
    while a:
        bit=a&-a;k=bit.bit_length()-1
        if k&1:d|=1<<(k-1)
        a^=bit
    return d


def _radical(a,check):
    # Iterative decomposition avoids recursion proportional to degree.
    out=1
    while a!=1:
        check();d=_derivative(a)
        if not d:a=_sqrt(a);continue
        g=_gcd(a,d);q,r=_divmod(a,g)
        if r:raise RuntimeError("BINARY_POLYNOMIAL_RADICAL")
        out=_lcm(out,q);a=g
    return out


def _polynomial_on_vector(columns,p,v,check):
    # Horner: each multiply is the exact same binary operator.
    x=0
    for i in reversed(range(p.bit_length())):
        check();x=_apply(columns,x)
        if p>>i&1:x^=v
    return x


def _cyclic_polynomial(columns,v,check):
    rows={};n=len(columns)
    for i in range(n+1):
        check();coef=1<<i;x=v
        while x:
            p=x.bit_length()-1
            if p not in rows:rows[p]=(x,coef);break
            row,combination=rows[p];x^=row;coef^=combination
        else:return coef
        v=_apply(columns,v)
    raise RuntimeError("BINARY_KRYLOV_DEPENDENCE")


def _pow_x_mod(exp,p,check):
    x=2;out=1
    while exp:
        check()
        if exp&1:out=_mod(_mul(out,x),p)
        x=_mod(_square(x),p);exp>>=1
    return out


@optional_proof
def binary_map_order_multiple(columns,check):
    """Return a proved integer multiple of the order, or decline.

    Every cyclic basis-vector relation is exact; their polynomial lcm
    annihilates the entire operator. The Frobenius factors give an
    odd order multiple, and the radical multiplicity gives its 2-part.
    """
    n=len(columns)
    if not n:return 1
    storage=ProofStorage(check);check=storage.check
    storage.fits(n*(2*getsizeof((1<<n)-1)+getsizeof((0,0))+3*storage.pointer))
    poly=1
    for j in range(n):
        check();v=1<<j
        if not _polynomial_on_vector(columns,poly,v,check):continue
        poly=_lcm(poly,_cyclic_polynomial(columns,v,check))
        if poly.bit_length()==n+1:break
    if not poly&1:return None
    # Independently check the annihilator on all ambient basis vectors.
    for j in range(n):
        if _polynomial_on_vector(columns,poly,1<<j,check):raise RuntimeError("BINARY_MAP_ANNIHILATOR")
    radical=_radical(poly,check);rest=radical;x=2;degree=0;odd=1
    while rest!=1:
        check();degree+=1
        x=_mod(_square(x),rest)
        factor=_gcd(rest,x^2)
        if factor!=1:
            odd=lcm(odd,(1<<degree)-1)
            rest,remainder=_divmod(rest,factor)
            if remainder:raise RuntimeError("BINARY_ORDER_FACTOR")
            if rest!=1:x=_mod(x,rest)
    # Radical power supplies exactly enough multiplicity to annihilate
    # repeated irreducibles, without factoring the irreducibles.
    power=1;raised=radical
    while _mod(raised,poly):
        check();storage.fits(2*getsizeof(raised)+getsizeof(poly))
        raised=_square(raised);power*=2
    period=odd*power
    if _pow_x_mod(period,poly,check)!=1:raise RuntimeError("BINARY_MAP_ORDER_MULTIPLE")
    return period


@optional_proof
def single_matrix_shared_bound(chart,check):
    r=chart.bits;identity=tuple(1<<j for j in range(r))
    classes={(cols,bias) for cols,bias in zip(chart.columns,chart.biases) if cols!=identity}
    if len(classes)!=1:return None
    cols,bias=next(iter(classes))
    # Homogeneous augmentation converts the affine order to a linear one.
    period=binary_map_order_multiple((*cols,bias|1<<r),check)
    if period is not None and 2*period<chart.lower_bound:return 2*period
    return None
