"""A rooted invariant affine module over finite residue rings.

Differences rather than absolute states expose torsion even when the root
contains units. A common torsion divisor is removed exactly; label-dependent
translations share a certified fixed anchor basis under the existing matrix ABI.
"""
from dataclasses import dataclass
from math import gcd, prod
from sys import getsizeof

from .affine_coordinates import _Budget, AffineBudgetExceeded
from .future_image_credit import ModuleBasis, _concat, _left_product
from .graph_definition import GraphDefinition
from .incoming_credit import _modular_reduce, _WORD, _no_wrap
from .incoming_image_credit import _uniform_ring
from .root_module_coordinates import _apply, _physical, _canonical
from .structural_storage import ProofStorage, optional_proof


def _native_mod(q):
    if q == _WORD:return 0
    return q if 2 <= q <= 1 << 31 else None


def _center(value,q):
    return value-q if value>q//2 or value==_WORD//2 else value


def _root_delta(g,origin,n,c,q,tick):
    image=_apply(g,origin,n,n,c,q,tick)
    return tuple((x-y)%q for x,y in zip(image,origin))


def _muladd_module(old, values, n, columns, q, tick):
    if old.image.contains(values,columns,tick):return old
    raw=ModuleBasis(values,columns,old.image)
    return ModuleBasis.compile(_concat(old,raw,n),n,old.columns+columns,q,tick)


@dataclass(frozen=True)
class AffineModuleGraph:
    source_digest: str
    graph: GraphDefinition
    source_modulus: int
    scale: int
    origin: tuple
    original_rows: int
    columns: int
    projection: tuple
    reconstruction: tuple
    divisors: tuple
    anchors: tuple
    anchor_projection: tuple

    @property
    def ring(self):return self.source_modulus or _WORD

    @property
    def reduced_ring(self):return self.ring//self.scale

    @property
    def hull_size(self):return prod(self.ring//d for d in self.divisors)**self.columns

    def decode(self,state):
        n,c,r=self.original_rows,self.columns,len(self.divisors)
        q=self.ring;h=self.scale
        native_mod=_native_mod(self.reduced_ring)
        if (not _canonical(state,native_mod,self.graph.state_elements)
                or list(state[r*c:])!=_physical(self.anchors,native_mod)
                or any((x%self.reduced_ring)%(self.divisors[i//c]//h)
                       for i,x in enumerate(state[:r*c]))):
            raise ValueError("AFFINE_MODULE_COORDINATE_DOMAIN")
        delta=_apply(self.reconstruction,tuple((x%self.reduced_ring)*h for x in state[:r*c]),n,r,c,q)
        return _physical(tuple((x+y)%q for x,y in zip(delta,self.origin)),self.source_modulus)

    def encode(self,state):
        n,c,r=self.original_rows,self.columns,len(self.divisors)
        q=self.ring;h=self.scale
        if not _canonical(state,self.source_modulus,n*c):
            raise ValueError("AFFINE_MODULE_PHYSICAL_DOMAIN")
        delta=tuple((x-y)%q for x,y in zip(state,self.origin))
        values=_apply(self.projection,delta,r,n,c,q)
        if any(x%self.divisors[i//c] for i,x in enumerate(values)):
            raise ValueError("AFFINE_MODULE_PHYSICAL_DOMAIN")
        result=_physical(tuple(x//h for x in values)+self.anchors,_native_mod(self.reduced_ring))
        if self.decode(result)!=list(state):
            raise ValueError("AFFINE_MODULE_PHYSICAL_DOMAIN")
        return result

    def proof(self):
        bound=self.hull_size
        return dict(schema=1,kind="matrix-affine-module-v1",
                    original_graph_sha256=self.source_digest,native_graph_sha256=self.graph.digest(),
                    original_state_elements=len(self.origin),native_state_elements=self.graph.state_elements,
                    hull_states=bound if bound<_WORD else None,source_modulus=self.source_modulus,
                    scale=self.scale,projection=list(self.projection),reconstruction=list(self.reconstruction),
                    divisors=list(self.divisors),anchors=list(self.anchors),
                    anchor_projection=list(self.anchor_projection))


def _certify(graph,P,D,divisors,scale,anchors,anchor_projection,budget):
    q=_uniform_ring(graph)
    if q is None:return None
    a=graph._data["action"];n,c=a["rows"],a["cols"]
    mod=a["generators"][0]["modulo"];origin=tuple(graph.start)
    r=len(divisors)
    if (type(scale) is not int or scale<1 or q%scale
            or not 1<=r<=n or not _canonical(origin,mod,n*c)
            or any(type(d) is not int or not scale<=d<q or q%d or d%scale for d in divisors)
            or len(P)!=r*n or len(D)!=n*r
            or any(type(x) is not int or not 0<=x<q for a in (P,D) for x in a)):
        return None
    p=q//scale;native_mod=_native_mod(p)
    if native_mod is None or len(anchors)%c:return None
    k=len(anchors)//c;w=r+k
    if (not 1<=k<=c or w*c>0xffffffff or len(anchor_projection)!=k*c
            or any(type(x) is not int or not 0<=x<p for row in (anchors,anchor_projection) for x in row)):
        return None
    tick=lambda:budget.charge(0)
    storage=ProofStorage(tick)
    storage.fits((4*n*r+4*r*r+4*n*c+4*r*c+4*k*c+3*k*k+len(a["generators"])*w*w)
                 *(storage.pointer+getsizeof(q)))
    eye=lambda d:tuple(int(i==j) for i in range(d) for j in range(d))
    if _apply(P,D,r,n,r,q,tick)!=eye(r):return None
    # A fixed anchor basis is shared by every generator and physical column.
    Bt=tuple(anchors[i*c+j] for j in range(c) for i in range(k))
    Vt=tuple(anchor_projection[i*c+j] for j in range(c) for i in range(k))
    if _apply(anchor_projection,Bt,k,c,k,p,tick)!=eye(k):return None
    moves=[]
    for g in a["generators"]:
        tick()
        A=g["matrix"]
        image=_apply(A,D,n,n,r,q,tick)
        reduced=_apply(P,image,r,n,r,q,tick)
        scaled=tuple(x*divisors[i%r]%q for i,x in enumerate(reduced))
        if (any(x%divisors[i//r] for i,x in enumerate(scaled))
                or _apply(D,scaled,n,r,r,q,tick)!=tuple(x*divisors[i%r]%q for i,x in enumerate(image))):
            return None
        delta=_root_delta(A,origin,n,c,q,tick)
        bias=_apply(P,delta,r,n,c,q,tick)
        if (any(x%divisors[i//c] for i,x in enumerate(bias))
                or _apply(D,bias,n,r,c,q,tick)!=delta):
            return None
        b=tuple(x//scale for x in bias)
        H=_apply(b,Vt,r,c,k,p,tick)
        if _apply(H,anchors,r,k,c,p,tick)!=b:return None
        top=tuple(v for i in range(r) for v in (*reduced[i*r:(i+1)*r],*H[i*k:(i+1)*k]))
        bottom=tuple(int(j==r+i) for i in range(k) for j in range(w))
        native=tuple(_center(v%p,p) for v in top+bottom)
        # Stronger than necessary: all canonical values are safe, preserving
        # the existing affine-packed compiler's arithmetic precondition.
        if native_mod and _WORD%native_mod and not _no_wrap(native,w,native_mod):return None
        moves.append((native,native_mod))
    bound=prod(q//d for d in divisors)**c
    old=graph._data["expected_max_unique_states"]
    if old is not None:bound=min(bound,old)
    native=GraphDefinition.matrix(w,c,moves,_physical((0,)*(r*c)+anchors,native_mod),
                                  generator_names=graph.generator_names,
                                  expected_max_unique_states=bound if bound<_WORD else None)
    return AffineModuleGraph(graph.digest(),native,mod,scale,origin,n,c,tuple(P),tuple(D),
                             tuple(divisors),tuple(anchors),tuple(anchor_projection))


@optional_proof
def compile_affine_module_graph(graph,*,deadline=None,check=None,max_native_rows=None):
    """Exact least invariant displacement module plus shared bias row basis."""
    budget=_Budget(None,deadline,check);tick=lambda:budget.charge(0)
    try:
        q=_uniform_ring(graph)
        if q is None:return None
        a=graph._data["action"];n,c=a["rows"],a["cols"]
        mod=a["generators"][0]["modulo"];origin=tuple(graph.start)
        if not _canonical(origin,mod,n*c):return None
        moves=tuple(dict.fromkeys(tuple(g["matrix"]) for g in a["generators"]))
        module=ModuleBasis.compile((),n,0,q,tick)
        for A in moves:
            module=_muladd_module(module,_root_delta(A,origin,n,c,q,tick),n,c,q,tick)
        while True:
            tick()
            count=module.image.cardinality
            if count in (1,q**n):return None
            for A in moves:
                image=_left_product(A,module.values,n,module.columns,q,tick)
                module=_muladd_module(module,image,n,module.columns,q,tick)
            if count==module.image.cardinality:break
        _,diag,U,W=_modular_reduce(module.values,n,q,tick,columns=module.columns,transform=True,basis=True)
        active=tuple(i for i,x in enumerate(diag) if gcd(q,x)<q)
        if not active:return None
        divisors=tuple(gcd(q,diag[i]) for i in active)
        scale=gcd(q,*divisors)
        if _native_mod(q//scale) is None:scale=1
        r=len(active);p=q//scale
        # One nonzero bias requires at least one fixed anchor. Without any
        # modulus gain, there can be no improvement if even this exceeds n.
        if (r+1>=n and scale==1 or
                max_native_rows is not None and r+1>max_native_rows):return None
        P=tuple(U[i][j] for i in active for j in range(n))
        D=tuple(W[i][j] for i in range(n) for j in active)
        # Generate the bias-row module in the dual column space. Stream one
        # label at a time; no n*g*c matrix or dense orbit is materialized.
        bias_module=ModuleBasis.compile((),c,0,p,tick)
        for A in moves:
            b=_apply(P,_root_delta(A,origin,n,c,q,tick),r,n,c,q,tick)
            if any(x%scale for x in b):return None
            transposed=tuple(b[i*c+j]//scale for j in range(c) for i in range(r))
            bias_module=_muladd_module(bias_module,transposed,c,r,p,tick)
        _,diag,U,W=_modular_reduce(bias_module.values,c,p,tick,columns=bias_module.columns,
                                   transform=True,basis=True)
        ids=tuple(i for i,x in enumerate(diag) if gcd(p,x)<p)
        if not ids or max_native_rows is not None and r+len(ids)>max_native_rows:return None
        anchors=tuple(W[j][i] for i in ids for j in range(c))
        projection=tuple(U[i][j] for i in ids for j in range(c))
        return _certify(graph,P,D,divisors,scale,anchors,projection,budget)
    except AffineBudgetExceeded:
        return None


def restore_affine_module_graph(graph,supplied):
    if not isinstance(supplied,dict) or supplied.get("kind")!="matrix-affine-module-v1":return None
    if "column_chart" in supplied:return _restore_joint(graph,supplied)
    fields=("projection","reconstruction","divisors","anchors","anchor_projection")
    if any(not isinstance(supplied.get(f),list) for f in fields):return None
    p,d,div,b,v=(tuple(supplied[f]) for f in fields)
    plan=_certify(graph,p,d,div,supplied.get("scale"),b,v,_Budget(None,None,None))
    return plan if plan is not None and plan.proof()==supplied else None


@dataclass(frozen=True)
class JointAffineModuleGraph:
    column: object
    module: AffineModuleGraph

    @property
    def graph(self):return self.module.graph

    @property
    def source_digest(self):return self.column.source_digest

    @property
    def hull_size(self):return self.module.hull_size

    def encode(self,state):return self.module.encode(self.column.project(state))

    def decode(self,state):return self.column.expand(self.module.decode(state))

    def proof(self):
        bound=self.hull_size
        return dict(schema=1,kind="matrix-affine-module-v1",
                    original_graph_sha256=self.source_digest,native_graph_sha256=self.graph.digest(),
                    original_state_elements=self.column.rows*self.column.columns,
                    native_state_elements=self.graph.state_elements,
                    hull_states=bound if bound<_WORD else None,
                    column_chart=self.column.proof(),module_chart=self.module.proof())


@optional_proof
def compile_joint_affine_module_graph(graph,projected,column_proof,*,deadline=None,check=None):
    from .root_module_coordinates import compile_column_chart
    try:
        column=compile_column_chart(graph,projected,column_proof,_Budget(None,deadline,check))
        if column is None:return None
        module=compile_affine_module_graph(column.graph,deadline=deadline,check=check)
        return None if module is None else JointAffineModuleGraph(column,module)
    except AffineBudgetExceeded:
        return None


def _restore_joint(graph,supplied):
    from .root_module_coordinates import _certify_columns
    c=supplied.get("column_chart")
    fields=("selected","coefficient","offset")
    if not isinstance(c,dict) or any(not isinstance(c.get(k),list) for k in fields):return None
    column=_certify_columns(graph,*(tuple(c[k]) for k in fields),_Budget(None,None,None))
    inner=supplied.get("module_chart")
    if column is None or not isinstance(inner,dict) or "column_chart" in inner:return None
    module=restore_affine_module_graph(column.graph,inner)
    if module is None:return None
    plan=JointAffineModuleGraph(column,module)
    return plan if plan.proof()==supplied else None


def enables_existing_word_packing(original, candidate, deadline):
    """Capacity-only decision: prior word graph cannot use u32 residue pack.

    A validated candidate key must improve the raw key, and even if workers
    lack the packed ABI, the caller has retained a no-larger raw fallback.
    This is not native admission or a measured execution forecast.
    """
    if original._data["action"]["generators"][0]["modulo"]!=0:return False
    if not candidate._data["action"]["generators"][0]["modulo"]:return False
    from .affine_coordinates import compile_matrix_coordinates
    from .matrix_residue import compile_matrix_residue
    from .affine_packed import certificate
    try:
        coordinates=compile_matrix_coordinates(candidate,precompress=False,deadline=deadline)
        if coordinates is None:
            coordinates=compile_matrix_residue(candidate,deadline=deadline,packed=True)
        if coordinates is None:return False
        proof=certificate(candidate,coordinates)
        return proof["key_bytes"]<=24 and proof["key_bytes"]<8*original.state_elements
    except (AffineBudgetExceeded,ValueError):
        return False
