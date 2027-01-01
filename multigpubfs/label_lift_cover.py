"""Exact future exclusion for mixed physical moduli, including coprime ones.

These are set-membership overapproximations, NOT physical indegree bounds.
"""
from dataclasses import dataclass
from math import gcd,lcm
from sys import getsizeof
from time import perf_counter
from .incoming_credit import _no_wrap,_WORD
from .future_image_credit import ModuleBasis,_left_product
from .structural_storage import ProofStorage,ProofUnavailable


@dataclass(frozen=True)
class _Branch:
    bound:int # zero: whole signed word
    basis:ModuleBasis


def _includes(outer,inner,n,check):
    return (not outer.bound or inner.bound and outer.bound>=inner.bound) and \
        outer.basis.image.contains(inner.basis.values,inner.basis.columns,check)


def _insert(cover,branch,n,check):
    if any(_includes(old,branch,n,check) for old in cover):return False
    cover[:]=[old for old in cover if not _includes(branch,old,n,check)]
    cover.append(branch);return True


def _zero_rows(basis,bound,n,q):
    if not bound:return ()
    # All possible coordinate values in the ambient ring form dR.
    # Within [0,bound), d>=bound leaves only the physical value zero.
    return tuple(i for i in range(n) if gcd(q,*basis.values[i*basis.columns:(i+1)*basis.columns])>=bound)


def _refine(branch,n,q,check,storage):
    rows=_zero_rows(branch.basis,branch.bound,n,q)
    if not rows:return branch.basis
    zeros=set(rows);b=branch.basis
    storage.refresh()
    storage.fits(n*(storage.tuple_bytes(b.columns)+b.columns*getsizeof(q)))
    # Project the certified-zero coordinates away. Every feasible
    # physical source is fixed by this projection, so no source is lost.
    values=tuple(0 if i in zeros else b.values[i*b.columns+j]
                 for i in range(n) for j in range(b.columns))
    return ModuleBasis.compile(values,n,b.columns,q,check)


@dataclass(frozen=True)
class LiftStep:
    source_level:int
    target_level:int
    offset:int
    ring:int
    rows:int
    columns:int
    target_branches:tuple # (physical bound, ResidueImage)
    products:int
    fixed:bool
    preparation_seconds:float

    @property
    def earliest_next_depth(self):return max(1,self.source_level+self.offset)
    @property
    def target_images(self):return tuple(image for _,image in self.target_branches)
    @property
    def word_ring(self):return self.ring==_WORD

    def may_receive(self,target,next_depth,check=None):
        if next_depth<self.earliest_next_depth:raise ValueError("CREDIT_FUTURE_DEPTH")
        if len(target)!=self.rows*self.columns:raise ValueError("CREDIT_FUTURE_QUERY")
        return any((not bound or all(0<=x<bound for x in target)) and
                   image.contains(target,self.columns,check)
                   for bound,image in self.target_branches)


class LabelLiftCover:
    """The union of output-range/intermediate-module pairs.

    If signed wrap is possible, work in the word ring. Otherwise use
    the exact lcm of all positive moduli. A modulo-m action has the
    lifted target module A B + mR^n; the residual is unnecessary on
    provably zero output rows. The range belongs to the individual
    label, not to the projected ring.
    """
    def __init__(self,graph,check=None):
        a=graph._data["action"]
        if a["kind"]!="matrix":raise ProofUnavailable("CREDIT_LABEL_LIFT_MATRIX")
        self.graph=graph;self.check=check
        self.n,self.m=a["rows"],a["cols"]
        source=tuple((tuple(g["matrix"]),g["modulo"]) for g in a["generators"])
        mods=tuple(m for _,m in source)
        maximum=max(mods)
        linear=all(mods) and all(_no_wrap(a,self.n,maximum) for a,_ in source)
        storage=ProofStorage(check)
        self.q=1 if linear else _WORD
        if linear:
            for mod in mods:
                storage.fits(getsizeof(self.q)+getsizeof(mod))
                self.q=lcm(self.q,mod)
        storage.fits(self.n*(storage.tuple_bytes(self.n)+self.n*getsizeof(self.q)))
        self.offset=int(bool(linear and self.q & (self.q-1) and
                             any(x<0 or x>=maximum for x in graph.start)))
        self.moves=tuple(dict.fromkeys((tuple(v%self.q for v in a),m) for a,m in source))
        n=self.n
        identity=tuple(int(i==j) for i in range(n) for j in range(n))
        self.cover=(_Branch(0,ModuleBasis.compile(identity,n,n,self.q,check)),)
        self.level=0;self.fixed=False;self.last=None

    def advance(self,*,fibers=False):
        if fibers:raise ValueError("LABEL_LIFT_NOT_PHYSICAL_CREDIT")
        if self.fixed:return self.last
        begin=perf_counter();n,q=self.n,self.q
        check=self.check
        storage=ProofStorage(check)
        target=[];products=0
        for source in self.cover:
            if check:check()
            b=_refine(source,n,q,check,storage)
            for a,mod in self.moves:
                if check:check()
                storage.refresh()
                storage.fits(n*(storage.tuple_bytes(b.columns)+b.columns*getsizeof(q)))
                product=_left_product(a,b.values,n,b.columns,q,check)
                products+=1
                if mod:
                    # If row AB vanishes in the containing ring, the
                    # physical dot product reduces to zero for this
                    # label (q is a multiple of m, or the word ring).
                    active=tuple(i for i in range(n) if any(product[i*b.columns:(i+1)*b.columns]))
                    d=gcd(mod,q)
                    residual=active if d<q else ()
                else:d=0;residual=()
                columns=b.columns+len(residual)
                storage.refresh()
                storage.fits(n*(storage.tuple_bytes(columns)+columns*getsizeof(q)))
                matrix=tuple(x for i in range(n) for x in
                    (*product[i*b.columns:(i+1)*b.columns],
                     *(d if i==j else 0 for j in residual)))
                basis=ModuleBasis.compile(matrix,n,columns,q,check)
                # Canonical output ranges can certify more zeros before
                # the next operation. The current branch retains range.
                branch=_Branch(mod,basis)
                if _insert(target,branch,n,check):
                    storage.retain(getsizeof(basis.values)+basis.image.retained_bytes())
        if not target:raise RuntimeError("CREDIT_LABEL_LIFT_EMPTY")
        fixed=(all(any(_includes(t,s,n,check) for t in target) for s in self.cover)
            and all(any(_includes(s,t,n,check) for s in self.cover) for t in target))
        step=LiftStep(self.level,self.level+1,self.offset,q,n,self.m,
            tuple((b.bound,b.basis.image) for b in target),products,fixed,perf_counter()-begin)
        # Advance only after every source/operator has a complete target.
        self.cover=tuple(target);self.level+=1;self.fixed=fixed;self.last=step
        return step
