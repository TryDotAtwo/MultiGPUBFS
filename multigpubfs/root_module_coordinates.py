"""Exact reachable linear-module row coordinates for uniform native matrix actions.

Unlike free-span certificates, nonunit invariant factors are retained. No orbit
cardinality or faster device execution is inferred from the module alone.
"""
from dataclasses import dataclass
from math import gcd, prod
from sys import getsizeof

from .affine_coordinates import _Budget, AffineBudgetExceeded
from .future_image_credit import ModuleBasis, _concat, _left_product
from .graph_definition import GraphDefinition, wrap_i64, I64_MIN, I64_MAX
from .incoming_credit import _modular_reduce, _WORD
from .incoming_image_credit import _uniform_ring
from .structural_storage import ProofStorage, optional_proof


def _canonical(state, modulus, size):
    return (len(state) == size and all(type(x) is int and
            (0 <= x < modulus if modulus else I64_MIN <= x <= I64_MAX) for x in state))


def _apply(a, x, rows, inner, cols, q, check=lambda: None):
    out = []
    for i in range(rows):
        check()
        terms = tuple((k, a[i*inner+k]) for k in range(inner) if a[i*inner+k])
        out.extend(sum(v*x[k*cols+j] for k,v in terms)%q for j in range(cols))
    return tuple(out)


def _physical(values, mod):
    return list(values) if mod else list(map(wrap_i64, values))


@dataclass(frozen=True)
class RootModuleGraph:
    source_digest: str
    graph: GraphDefinition
    modulus: int
    original_rows: int
    columns: int
    projection: tuple
    reconstruction: tuple
    divisors: tuple

    @property
    def ring(self):
        return self.modulus or _WORD

    @property
    def hull_size(self):
        return prod(self.ring//d for d in self.divisors)**self.columns

    def decode(self, state):
        r, c, q = len(self.divisors), self.columns, self.ring
        if not _canonical(state, self.modulus, r*c) or any(
                x % self.divisors[i//c] for i,x in enumerate(state)):
            raise ValueError("ROOT_MODULE_COORDINATES_DOMAIN")
        return _physical(_apply(self.reconstruction, state, self.original_rows, r,c,q), self.modulus)

    def encode(self, state):
        r,c,q = len(self.divisors),self.columns,self.ring
        if not _canonical(state,self.modulus,self.original_rows*c):
            raise ValueError("ROOT_MODULE_PHYSICAL_DOMAIN")
        compact = _physical(_apply(self.projection,state,r,self.original_rows,c,q),self.modulus)
        if self.decode(compact) != list(state):
            raise ValueError("ROOT_MODULE_PHYSICAL_DOMAIN")
        return compact

    def proof(self):
        # JSON-native lists for stable archive replay independent of search.
        # No reachable-state cardinality is claimed, even for a singleton
        # Smith presentation that happens to have a simple orbit.
        bound=self.hull_size
        return dict(schema=1,kind="matrix-root-module-v1",original_graph_sha256=self.source_digest,
                    native_graph_sha256=self.graph.digest(),original_state_elements=self.original_rows*self.columns,
                    native_state_elements=self.graph.state_elements,hull_states=bound if bound<_WORD else None,
                    modulus=self.modulus,projection=list(self.projection),
                    reconstruction=list(self.reconstruction),divisors=list(self.divisors))


def _certify(graph, projection, reconstruction, divisors, budget):
    q = _uniform_ring(graph)
    if q is None:
        return None
    action = graph._data["action"]
    n,c=action["rows"],action["cols"]
    mod=action["generators"][0]["modulo"]
    r=len(divisors)
    if (not 0<r<n or not _canonical(graph.start,mod,n*c)
            or any(type(d) is not int or d<1 or d>=q or q%d for d in divisors)
            or len(projection)!=r*n or len(reconstruction)!=n*r
            or any(type(x) is not int or not 0<=x<q for values in (projection,reconstruction) for x in values)):
        return None
    tick=lambda:budget.charge(0)
    storage=ProofStorage(tick)
    # Peak: image, reduced, scaled, reconstructed and transition arrays,
    # including the additional retained generator coefficients. The exact
    # original host graph is not charged twice here.
    storage.fits((4*n*r+4*r*r+2*n*c+2*r*c+len(action["generators"])*r*r)
                 *(storage.pointer+getsizeof(q)))
    # P D = I, so the chart is injective even on the entire ambient box.
    if _apply(projection,reconstruction,r,n,r,q,tick)!=tuple(int(i==j) for i in range(r) for j in range(r)):
        return None
    root=tuple(graph.start)
    z=_apply(projection,root,r,n,c,q,tick)
    if (any(v%divisors[i//c] for i,v in enumerate(z))
            or _physical(_apply(reconstruction,z,n,r,c,q,tick),mod)!=list(root)):
        return None
    moves=[]
    for g in action["generators"]:
        tick()
        # G D need not close on arbitrary ambient coordinates. Restrict to
        # diagonal ideal d_j R: these are the exact admissible coordinates.
        image=_apply(g["matrix"],reconstruction,n,n,r,q,tick)
        reduced=_apply(projection,image,r,n,r,q,tick)
        scaled=tuple(v*divisors[i%r]%q for i,v in enumerate(reduced))
        if any(v%divisors[i//r] for i,v in enumerate(scaled)):
            return None
        if _apply(reconstruction,scaled,n,r,r,q,tick)!=tuple(
                v*divisors[i%r]%q for i,v in enumerate(image)):
            return None
        # Balanced signed representatives preserve the real wrap-then-mod
        # operation, with a separate proof for non-power-of-two moduli.
        native=tuple(x-q if x>q//2 or x==_WORD//2 else x for x in reduced)
        if mod and _WORD%mod:
            for i in range(r):
                # Only multiples d_j are admissible. The largest canonical
                # value is q-d_j, so these signed extrema are exact on the box.
                extrema=[a*(q-d) for a,d in zip(native[i*r:(i+1)*r],divisors)]
                if sum(min(0,v) for v in extrema)<I64_MIN or sum(max(0,v) for v in extrema)>I64_MAX:
                    return None
        moves.append((native,mod))
    bound=prod(q//d for d in divisors)**c
    expected=graph._data["expected_max_unique_states"]
    if expected is not None:
        bound=min(bound,expected)
    native=GraphDefinition.matrix(r,c,moves,_physical(z,mod),generator_names=graph.generator_names,
                                  expected_max_unique_states=bound if bound<_WORD else None)
    return RootModuleGraph(graph.digest(),native,mod,n,c,tuple(projection),tuple(reconstruction),tuple(divisors))


@optional_proof
def compile_root_module_graph(graph, *, deadline=None, check=None):
    """Compute the least invariant row module containing all seed columns.

    W starts at image(X0); repeatedly add A_g W. Strict growth of this finite
    module increases cardinality by at least a factor of two. The compiler
    stops at equality, deadline/cancellation, or a full ambient module.
    """
    if graph.action_kind!="matrix":
        return None
    budget=_Budget(None,deadline,check)
    tick=lambda:budget.charge(0)
    try:
        q=_uniform_ring(graph)
        if q is None:
            return None
        action=graph._data["action"]
        n,c=action["rows"],action["cols"]
        mod=action["generators"][0]["modulo"]
        if n<2 or not _canonical(graph.start,mod,n*c):
            return None
        module=ModuleBasis.compile(tuple(graph.start),n,c,q,tick)
        moves=tuple(dict.fromkeys(tuple(v%q for v in g["matrix"]) for g in action["generators"]))
        while True:
            tick()
            before=module.image.cardinality
            if before==q**n:
                return None
            for a in moves:
                product=_left_product(a,module.values,n,module.columns,q,tick)
                if not module.image.contains(product,module.columns,tick):
                    raw=ModuleBasis(product,module.columns,module.image)
                    merged=_concat(module,raw,n)
                    module=ModuleBasis.compile(merged,n,2*module.columns,q,tick)
            if module.image.cardinality==before:
                break
        _,diag,u,w=_modular_reduce(module.values,n,q,tick,columns=module.columns,transform=True,basis=True)
        divisors=tuple(gcd(d,q) for d in diag)
        active=tuple(i for i,d in enumerate(divisors) if d<q)
        if not 0<len(active)<n:
            return None
        storage=ProofStorage(tick)
        storage.fits(2*n*(storage.tuple_bytes(len(active))+len(active)*getsizeof(q)))
        projection=tuple(u[i][j] for i in active for j in range(n))
        reconstruction=tuple(w[i][j] for i in range(n) for j in active)
        # Direct identities establish sufficiency without trusting the
        # search, torsion count, diagonalization, or input graph family.
        return _certify(graph,projection,reconstruction,tuple(divisors[i] for i in active),budget)
    except AffineBudgetExceeded:
        return None


def restore_root_module_graph(graph, supplied):
    """Revalidate the exact archived chart, never rerun its search policy."""
    if not isinstance(supplied,dict) or supplied.get("kind")!="matrix-root-module-v1":
        return None
    if "column_chart" in supplied:
        return _restore_joint(graph,supplied)
    fields=("projection","reconstruction","divisors")
    if any(not isinstance(supplied.get(k),list) for k in fields):
        return None
    plan=_certify(graph,*(tuple(supplied[k]) for k in fields),_Budget(None,None,None))
    return plan if plan is not None and plan.proof()==supplied else None


@dataclass(frozen=True)
class _ColumnChart:
    """Certified row-linear reconstruction with a fixed physical offset."""
    graph: GraphDefinition
    source_digest: str
    selected: tuple
    coefficient: tuple
    offset: tuple
    modulus: int
    rows: int
    columns: int

    def expand(self, state):
        q=self.modulus or _WORD
        if not _canonical(state,self.modulus,self.rows*len(self.selected)):
            raise ValueError("ROOT_MODULE_COLUMN_DOMAIN")
        values=_apply(state,self.coefficient,self.rows,len(self.selected),self.columns,q)
        return _physical(tuple((x+y)%q for x,y in zip(values,self.offset)),self.modulus)

    def project(self,state):
        if not _canonical(state,self.modulus,self.rows*self.columns):
            raise ValueError("ROOT_MODULE_COLUMN_DOMAIN")
        reduced=[state[i*self.columns+j] for i in range(self.rows) for j in self.selected]
        if self.expand(reduced)!=list(state):
            raise ValueError("ROOT_MODULE_COLUMN_DOMAIN")
        return reduced

    def proof(self):
        return dict(selected=list(self.selected),coefficient=list(self.coefficient),offset=list(self.offset))


def _certify_columns(graph, selected, coefficient, offset, budget):
    q=_uniform_ring(graph)
    if q is None:
        return None
    action=graph._data["action"]
    n,c=action["rows"],action["cols"]
    mod=action["generators"][0]["modulo"]
    k=len(selected)
    if (not 0<k<c or any(type(j) is not int or not 0<=j<c for j in selected)
            or len(set(selected))!=k or len(coefficient)!=k*c or len(offset)!=n*c
            or any(type(x) is not int or not 0<=x<q for row in (coefficient,offset) for x in row)
            or not _canonical(graph.start,mod,n*c)):
        return None
    # X -> X[:,J] must be a left inverse for the entire affine chart.
    if any(coefficient[i*c+j]!=int(i==t) for i in range(k) for t,j in enumerate(selected)):
        return None
    if any(offset[i*c+j] for i in range(n) for j in selected):
        return None
    tick=lambda:budget.charge(0)
    storage=ProofStorage(tick)
    storage.fits((3*n*c+2*n*k+k*c)*(storage.pointer+getsizeof(q)))
    for g in action["generators"]:
        if _apply(g["matrix"],offset,n,n,c,q,tick)!=tuple(offset):
            return None
    definition=graph.to_dict()
    definition["start"]=[definition["start"][i*c+j] for i in range(n) for j in selected]
    definition["action"]["cols"]=k
    reduced=GraphDefinition.from_dict(definition)
    chart=_ColumnChart(reduced,graph.digest(),tuple(selected),tuple(coefficient),tuple(offset),mod,n,c)
    if chart.expand(reduced.start)!=graph.start:
        return None
    return chart


@dataclass(frozen=True)
class JointRootModuleGraph:
    column: _ColumnChart
    module: RootModuleGraph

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
        return dict(schema=1,kind="matrix-root-module-v1",original_graph_sha256=self.source_digest,
                    native_graph_sha256=self.graph.digest(),
                    original_state_elements=self.column.rows*self.column.columns,
                    native_state_elements=self.graph.state_elements,
                    hull_states=bound if bound<_WORD else None,
                    column_chart=self.column.proof(),module_chart=self.module.proof())


@optional_proof
def compile_joint_root_module_graph(graph, projected, column_proof, *, deadline=None, check=None):
    """Compose two independently verified charts instead of choosing only one.

    Extract an affine column candidate from the existing decoder, then verify
    explicit algebraic identities from the original graph. Archive replay does
    not depend on the original column search or decoder implementation.
    """
    from .path_coordinates import restore_path_state
    budget=_Budget(None,deadline,check)
    try:
        q=_uniform_ring(graph)
        if q is None:return None
        n,c=graph._data["action"]["rows"],graph._data["action"]["cols"]
        selected=tuple(column_proof["representative_columns"])
        k=len(selected)
        if not 0<k<c:return None
        storage=ProofStorage(lambda:budget.charge(0))
        storage.fits((3*n*c+2*n*k+k*c)*(storage.pointer+getsizeof(q)))
        base=tuple(x%q for x in restore_path_state([0]*(n*k),column_proof))
        coeff=[]
        for j in range(k):
            budget.charge(0)
            sample=[0]*(n*k);sample[j]=1
            row=restore_path_state(sample,column_proof)
            coeff.extend((row[t]-base[t])%q for t in range(c))
        column=_certify_columns(graph,selected,tuple(coeff),base,budget)
        if column is None or column.graph.to_dict()!=projected.to_dict():
            return None
        module=compile_root_module_graph(column.graph,deadline=deadline,check=check)
        return None if module is None else JointRootModuleGraph(column,module)
    except AffineBudgetExceeded:
        return None


def _restore_joint(graph, supplied):
    c=supplied.get("column_chart")
    if not isinstance(c,dict) or any(not isinstance(c.get(k),list) for k in ("selected","coefficient","offset")):
        return None
    column=_certify_columns(graph,*(tuple(c[k]) for k in ("selected","coefficient","offset")),_Budget(None,None,None))
    if column is None:return None
    inner=supplied.get("module_chart")
    if not isinstance(inner,dict) or "column_chart" in inner:return None
    module=restore_root_module_graph(column.graph,inner)
    if module is None or not isinstance(module,RootModuleGraph):return None
    plan=JointRootModuleGraph(column,module)
    return plan if plan.proof()==supplied else None
