"""Target-dependent credit certificates over a certified uniform residue ring."""
from dataclasses import dataclass
from collections import Counter
from math import gcd,prod
from time import perf_counter
from .graph_definition import GraphDefinition
from .incoming_credit import _modular_reduce,_no_wrap,_WORD
from .structural_storage import ProofStorage,ProofUnavailable
from sys import getsizeof


@dataclass(frozen=True)
class ResidueImage:
    q: int
    rows: int
    constraints: tuple
    kernel: int

    @classmethod
    def compile(cls,matrix,n,q,check=None):
        _,diagonal,u,_=_modular_reduce(matrix,n,q,check,transform=True)
        return cls.from_reduction(n,q,diagonal,u,check)

    @classmethod
    def from_reduction(cls,n,q,diagonal,u,check=None):
        constraints=[]
        storage=ProofStorage(check)
        for row,d0 in zip(u,diagonal):
            d=gcd(d0,q)
            if d==1:
                continue  # a unit diagonal imposes no membership condition
            dense=tuple(v%d for v in row)
            nz=tuple(i for i,v in enumerate(dense) if v)
            # Same congruence, choose the smaller actual coefficient
            # representation; no hard-coded density cutoff.
            if 2*storage.tuple_bytes(len(nz))<storage.tuple_bytes(n):
                values=tuple(dense[i] for i in nz)
                constraints.append((d,nz,values))
            else:
                constraints.append((d,None,dense))
        return cls(q,n,tuple(constraints),prod(gcd(d,q) for d in diagonal))

    def contains(self,target,columns,check=None):
        if len(target)!=self.rows*columns:
            raise ValueError("CREDIT_IMAGE_SHAPE")
        tick=check if check is not None else lambda:None
        for d,indices,values in self.constraints:
            tick()
            for j in range(columns):
                terms=enumerate(values) if indices is None else zip(indices,values)
                if sum(v*target[i*columns+j] for i,v in terms)%d:
                    return False
        return True

    @property
    def cardinality(self):
        return self.q**self.rows//self.kernel

    def retained_bytes(self):
        return (getsizeof(self)+getsizeof(self.constraints)+
                sum(getsizeof(row)+getsizeof(row[1])+getsizeof(row[2])
                    for row in self.constraints))


def _uniform_ring(graph):
    action=graph._data["action"]
    if action["kind"]!="matrix":
        return None
    mods={g["modulo"] for g in action["generators"]}
    if len(mods)!=1:
        return None
    mod=next(iter(mods))
    if not mod:
        return _WORD
    if _WORD%mod==0 or all(_no_wrap(g["matrix"],action["rows"],mod) for g in action["generators"]):
        return mod
    return None


def _multiply(a,b,n,q,check):
    rows=[]
    for i in range(n):
        if check:check()
        terms=tuple((k,a[i*n+k]%q) for k in range(n) if a[i*n+k]%q)
        rows.extend(sum(value*b[k*n+j] for k,value in terms)%q for j in range(n))
    return tuple(rows)


@dataclass(frozen=True)
class ImageCreditPlan:
    ring: int
    rows: int
    columns: int
    word_ring: bool
    labels: tuple
    # Per label: ambient image, ambient fiber, optional cover fibers.
    source_image_count: int
    source_union_bound: int
    exceptional_targets: tuple
    ambient_exceptional_targets: tuple
    ambient_upper: int
    upper: int
    pair_products: int
    preparation_seconds: float

    def cap(self,target,check=None):
        target=tuple(target)
        if len(target)!=self.rows*self.columns:
            raise ValueError("CREDIT_TARGET_SHAPE")
        extra=self.exceptional_targets.count(target)
        total=extra
        # Uniform positive moduli can only output canonical residues.
        if not self.word_ring and any(v<0 or v>=self.ring for v in target):
            return total
        ambient_total=self.ambient_exceptional_targets.count(target)
        zero=all(v==0 for v in target)
        for image,ambient,fibers in self.labels:
            if not image.contains(target,self.columns,check):
                continue
            ambient_total+=ambient
            value=min(ambient,self.source_union_bound)
            if fibers is not None:
                active=[fiber for im,fiber in fibers if im.contains(target,self.columns,check)]
                # At target zero every nonempty source fiber contains
                # the same zero source. Subtract this common overlap.
                covered=sum(active)-(len(active)-1 if zero and active else 0)
                value=min(value,covered)
            total+=value
        return min(total,ambient_total,self.upper)


def compile_image_credit(graph,check=None,*,pair_products=True):
    """One-step canonical image cover; exact membership, conservative union.

    This optional certificate is not an enabled backend or a promise that
    evaluating every target will pay. General mixed/wrap cases stay on
    the independent uniform bound.
    """
    q=_uniform_ring(graph)
    if q is None:
        return None
    began=perf_counter()
    action=graph._data["action"];n,m=action["rows"],action["cols"]
    mod=action["generators"][0]["modulo"]
    moves=tuple(tuple(g["matrix"]) for g in action["generators"])
    storage=ProofStorage(check)
    tick=check if check is not None else lambda:None
    images={}
    def descriptor(a):
        a=tuple(v%q for v in a)
        found=images.get(a)
        if found is not None:return found
        storage.refresh()
        required=storage.tuple_bytes(n*n)+n*(storage.tuple_bytes(n)+n*getsizeof(q))
        storage.fits(required)
        im=ResidueImage.compile(a,n,q,check)
        storage.retain(getsizeof(a)+im.retained_bytes())
        images[a]=im
        return im
    cover=[]
    for a in dict.fromkeys(moves):
        tick()
        im=descriptor(a)
        if any(old.contains(a,n,check) for _,old in cover):
            continue
        cover=[(b,old) for b,old in cover if not im.contains(b,n,check)]
        cover.append((a,im))
    domain=q**(n*m)
    union=min(domain,sum(im.cardinality**m for _,im in cover)-max(0,len(cover)-1))
    full_source=any(im.cardinality==q**n for _,im in cover)
    root=tuple(graph.start)
    def inside(state):
        return not mod or all(0<=v<q for v in state)
    def covered(state):
        return inside(state) and any(im.contains(state,m,check) for _,im in cover)
    def successors(state):
        return tuple(tuple(GraphDefinition._multiply(a,state,n,m,mod)) for a in moves)
    # On a non-power modulus, the no-wrap certificate is for the
    # post-action domain only. An exceptional root may itself wrap and
    # produce a first successor outside the linear image cover. Include
    # every such distinct source explicitly; all later transitions
    # from post-domain states are certified linear.
    exceptional=[]
    if not covered(root):
        exceptional.append(root)
    if not inside(root):
        for child in successors(root):
            if not covered(child) and child not in exceptional:
                exceptional.append(child)
    extra=tuple(y for x in exceptional for y in successors(x))
    ambient_extra=tuple(y for x in exceptional if not inside(x) for y in successors(x))
    labels=[]
    ambient_total=0;upper=0;products=0
    for b in moves:
        tick()
        im=descriptor(b);ambient=im.kernel**m
        ambient_total+=ambient
        bound=min(ambient,union)
        fibers=None
        if pair_products and not full_source and ambient>1:
            # The image quotient factor is an exact integer; source images
            # may overlap, so summing their fibers is only an upper bound.
            values=[]
            existing=set(images)
            try:
                for a,source in cover:
                    product=_multiply(b,a,n,q,check)
                    composed=descriptor(product)
                    if composed.kernel%source.kernel:
                        raise RuntimeError("CREDIT_IMAGE_FIBER_RATIO")
                    values.append((composed,(composed.kernel//source.kernel)**m))
                    products+=1
                fibers=tuple(values)
            except (ProofUnavailable,MemoryError):
                fibers=None
                values.clear()
                for key in set(images)-existing:
                    del images[key]
                storage.refresh()
            if fibers is not None:bound=min(bound,sum(v for _,v in fibers))
        labels.append((im,ambient,fibers));upper+=bound
    # A root outside the ambient domain contributes once per label; one
    # outside the cover but inside domain is already included in ambient.
    # The extra list is exact target-specific for the covered plan.
    root_upper=max(Counter(extra).values(),default=0)
    ambient_total+=max(Counter(ambient_extra).values(),default=0)
    upper=min(ambient_total,upper+root_upper)
    return ImageCreditPlan(q,n,m,not mod,tuple(labels),len(cover),union,extra,ambient_extra,
                           ambient_total,upper,products,perf_counter()-began)
