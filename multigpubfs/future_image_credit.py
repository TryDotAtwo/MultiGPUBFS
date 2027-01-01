"""Nested reachable-image certificates for future-only directed credits."""
from dataclasses import dataclass
from collections import Counter
from time import perf_counter
from sys import getsizeof
from .graph_definition import GraphDefinition
from .incoming_image_credit import ResidueImage,_uniform_ring,_multiply
from .incoming_credit import _modular_reduce
from math import gcd
from .structural_storage import ProofStorage,ProofUnavailable


def _union_size(cover,q,n,m):
    return min(q**(n*m),sum(im.cardinality**m for _,im in cover)-max(0,len(cover)-1))


def _add_maximal(cover,matrix,image,n,check):
    # im(matrix) is contained in im(other) iff every generator column
    # is a member. Image of a contained module stays contained under
    # every next linear operator, so pruning is semantics-preserving.
    if any(other.contains(matrix,n,check) for _,other in cover):
        return
    cover[:]=[(a,other) for a,other in cover if not image.contains(a,n,check)]
    cover.append((matrix,image))


def _root_offset(graph,q,check=None):
    action=graph._data["action"];n,m=action["rows"],action["cols"]
    mod=action["generators"][0]["modulo"]
    root=tuple(graph.start)
    if mod and any(v<0 or v>=q for v in root):
        for g in action["generators"]:
            if check:check()
            a=g["matrix"]
            actual=tuple(GraphDefinition._multiply(a,root,n,m,mod))
            linear=tuple(sum(a[i*n+k]*root[k*m+j] for k in range(n))%q
                         for i in range(n) for j in range(m))
            if actual!=linear:
                return 1
    return 0


@dataclass(frozen=True)
class FutureCreditStep:
    source_level: int
    target_level: int
    offset: int
    ring: int
    rows: int
    columns: int
    word_ring: bool
    target_images: tuple
    label_fibers: tuple | None
    source_union_bound: int
    global_upper: int | None
    fixed: bool
    products: int
    preparation_seconds: float

    @property
    def earliest_next_depth(self):
        # Root must already be expanded, even for the ambient C_0.
        return max(1,self.source_level+self.offset)

    def may_receive(self,target,next_depth,check=None):
        """Conservative membership of possible future target keys."""
        if next_depth<self.earliest_next_depth:
            raise ValueError("CREDIT_FUTURE_DEPTH")
        if len(target)!=self.rows*self.columns:
            raise ValueError("CREDIT_FUTURE_QUERY")
        if not self.word_ring and any(v<0 or v>=self.ring for v in target):
            return False
        return any(im.contains(target,self.columns,check) for im in self.target_images)

    def cap(self,target,remaining,next_depth,check=None):
        """Safe future credit at a global drain, never an all-time cap.

        next_depth is the smallest depth not yet completely expanded.
        No past occurrence is subtracted from the newly certified bound.
        """
        if remaining<0:
            raise ValueError("CREDIT_FUTURE_QUERY")
        if not self.may_receive(target,next_depth,check):
            return 0
        if not remaining:
            return 0
        if self.label_fibers is None:
            return remaining
        zero=all(v==0 for v in target)
        total=0
        for ambient,fibers,multiplicity in self.label_fibers:
            active=[count for im,count in fibers if im.contains(target,self.columns,check)]
            # Shared zero in every nonempty fiber, as in the static plan.
            count=sum(active)-(len(active)-1 if zero and active else 0)
            total+=multiplicity*min(ambient,self.source_union_bound,count)
            if total>=remaining:
                return remaining
        return total


class NestedImageCover:
    """One-step-at-a-time image cover, without enumerating action words.

    The caller may stop at any level; no future level is applied earlier
    than its certified committed BFS depth. A declined step leaves the
    prior cover intact.
    """
    def __init__(self,graph,check=None):
        q=_uniform_ring(graph)
        if q is None:
            raise ProofUnavailable("CREDIT_FUTURE_RING_UNCERTIFIED")
        self.graph,self.q,self.check=graph,q,check
        action=graph._data["action"]
        self.n,self.m=action["rows"],action["cols"]
        self.mod=action["generators"][0]["modulo"]
        self.moves=Counter(tuple(v%q for v in g["matrix"]) for g in action["generators"])
        self.tick=check if check is not None else lambda:None
        # If the exceptional root's physical first transition differs
        # from ring arithmetic, the certified linear suffix can be one
        # operation shorter. Check actual equality, not just coefficient
        # sizes. Subsequent states are in the certified residue domain.
        self.offset=_root_offset(graph,q,check)
        identity=tuple(int(i==j) for i in range(self.n) for j in range(self.n))
        self.cover=((identity,ResidueImage.compile(identity,self.n,q,check)),)
        self.level=0
        self.fixed=False
        self.last=None

    def advance(self,*,fibers=True):
        upgrade=self.fixed and self.last.label_fibers is None and fibers
        if self.fixed and not upgrade:
            return self.last
        began=perf_counter()
        n,q,m=self.n,self.q,self.m
        storage=ProofStorage(self.check)
        target=[]
        cache={}
        records=[] if fibers else None
        products=0
        source_union=_union_size(self.cover,q,n,m)
        def image(a):
            result=cache.get(a)
            if result is not None:return result
            storage.refresh()
            storage.fits(storage.tuple_bytes(n*n)+2*n*(storage.tuple_bytes(n)+n*getsizeof(q)))
            result=ResidueImage.compile(a,n,q,self.check)
            storage.retain(getsizeof(a)+result.retained_bytes())
            cache[a]=result
            return result
        for b,labels in self.moves.items():
            self.tick()
            ambient=image(b).kernel**m if fibers else None
            row_fibers=[]
            for a,source in self.cover:
                self.tick()
                product=_multiply(b,a,n,q,self.check)
                products+=1
                im=image(product)
                _add_maximal(target,product,im,n,self.check)
                if fibers:
                    ratio,remainder=divmod(im.kernel,source.kernel)
                    if remainder:raise RuntimeError("CREDIT_FUTURE_FIBER_RATIO")
                    row_fibers.append((im,ratio**m))
            if fibers:
                records.append((ambient,tuple(row_fibers),labels))
        # C_(k+1) is always a subset of C_k. A certified containment
        # of every old module in some new one proves equality of covers.
        fixed=all(any(im.contains(a,n,self.check) for _,im in target) for a,_ in self.cover)
        upper=None if records is None else sum(
            labels*min(ambient,source_union,sum(v for _,v in rows))
            for ambient,rows,labels in records)
        source_level=self.last.source_level if upgrade else self.level
        target_level=self.last.target_level if upgrade else self.level+1
        step=FutureCreditStep(source_level,target_level,self.offset,q,n,m,not self.mod,
                    tuple(im for _,im in target),None if records is None else tuple(records),
                    source_union,upper,fixed,products,perf_counter()-began)
        # Only now replace the previous certified cover. A failure before
        # this assignment has no effect on prior applied credit rules.
        self.cover=tuple(target)
        if not upgrade:
            self.level+=1
        self.fixed=fixed
        self.last=step
        return step

@dataclass(frozen=True)
class ModuleBasis:
    values: tuple
    columns: int
    image: ResidueImage

    @classmethod
    def compile(cls,values,n,columns,q,check=None):
        _,diagonal,u,w=_modular_reduce(values,n,q,check,columns=columns,
                                       transform=True,basis=True)
        image=ResidueImage.from_reduction(n,q,diagonal,u,check)
        divisors=tuple(gcd(d,q) for d in diagonal)
        active=tuple(i for i,d in enumerate(divisors) if d<q)
        # A=U^-1 D V^-1, and V^-1 is surjective. The nonzero
        # columns of U^-1 diag(gcd(d_i,q)) generate exactly im A.
        basis=tuple(w[i][j]*divisors[j]%q for i in range(n) for j in active)
        return cls(basis,len(active),image)


def _left_product(b,a,n,columns,q,check=None):
    result=[]
    for i in range(n):
        if check:check()
        terms=tuple((k,b[i*n+k]) for k in range(n) if b[i*n+k])
        result.extend(sum(v*a[k*columns+j] for k,v in terms)%q for j in range(columns))
    return tuple(result)


def _concat(a,b,n):
    return tuple(v for i in range(n) for row in
                 (a.values[i*a.columns:(i+1)*a.columns],
                  b.values[i*b.columns:(i+1)*b.columns]) for v in row)


class LinearModuleEnvelope:
    """Bounded-width envelope M_(k+1)=sum_B B M_k of all suffix images.

    One module instead of exponentially many distinct images. Exact
    containment M_(k+1)⊆M_k; each strict reduction loses at least a
    factor of two in finite cardinality. Membership certificates are
    weaker than the union cover, but can be dramatically cheaper.
    """
    def __init__(self,graph,check=None):
        q=_uniform_ring(graph)
        if q is None:raise ProofUnavailable("CREDIT_FUTURE_RING_UNCERTIFIED")
        self.graph,self.q,self.check=graph,q,check
        action=graph._data["action"]
        self.n,self.m=action["rows"],action["cols"]
        self.mod=action["generators"][0]["modulo"]
        self.moves=Counter(tuple(v%q for v in g["matrix"]) for g in action["generators"])
        self.offset=_root_offset(graph,q,check)
        self.level=0;self.fixed=False;self.last=None
        identity=tuple(int(i==j) for i in range(self.n) for j in range(self.n))
        self.basis=ModuleBasis.compile(identity,self.n,self.n,q,check)

    def advance(self,*,fibers=True):
        upgrade=self.fixed and self.last.label_fibers is None and fibers
        if self.fixed and not upgrade:return self.last
        began=perf_counter()
        n,q,m=self.n,self.q,self.m
        source=self.basis
        destination=ModuleBasis.compile((),n,0,q,self.check)
        records=[] if fibers else None
        products=0
        for b,labels in self.moves.items():
            if self.check:self.check()
            values=_left_product(b,source.values,n,source.columns,q,self.check)
            products+=1
            if fibers:
                part=ModuleBasis.compile(values,n,source.columns,q,self.check)
                ratio,remainder=divmod(part.image.kernel,source.image.kernel)
                if remainder:raise RuntimeError("CREDIT_MODULE_FIBER_RATIO")
                count=ratio**m
                records.append((count,((part.image,count),),labels))
                if not destination.image.contains(part.values,part.columns,self.check):
                    merged=_concat(destination,part,n)
                    destination=ModuleBasis.compile(merged,n,destination.columns+part.columns,q,self.check)
            elif not destination.image.contains(values,source.columns,self.check):
                # No individual label descriptor needed for zero-only
                # membership; compress the actual span in one step.
                raw=ModuleBasis(values,source.columns,source.image)
                merged=_concat(destination,raw,n)
                destination=ModuleBasis.compile(merged,n,destination.columns+source.columns,q,self.check)
            if not fibers and destination.image.cardinality==source.image.cardinality:
                # Every remaining B image is already contained in the
                # source envelope M_k; equality proves this step fixed.
                break
        if not source.image.contains(destination.values,destination.columns,self.check):
            raise RuntimeError("CREDIT_MODULE_NOT_NESTED")
        fixed=destination.image.cardinality==source.image.cardinality
        if destination.image.cardinality>source.image.cardinality:
            raise RuntimeError("CREDIT_MODULE_CARDINALITY")
        upper=None if records is None else sum(ambient*labels for ambient,_,labels in records)
        source_level=self.last.source_level if upgrade else self.level
        target_level=self.last.target_level if upgrade else self.level+1
        step=FutureCreditStep(source_level,target_level,self.offset,q,n,m,not self.mod,
                (destination.image,),None if records is None else tuple(records),
                source.image.cardinality**m,upper,fixed,products,perf_counter()-began)
        self.basis=destination
        if not upgrade:self.level+=1
        self.last,self.fixed=step,fixed
        return step
