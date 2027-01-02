"""Exact host affine charts on finite products of residue ideals."""
from dataclasses import dataclass
from math import gcd,prod
from sys import getsizeof

from .graph_definition import I64_MAX
from .incoming_credit import _modular_reduce
from .additive_translation_product import _solve
from .rooted_ideal_key import least_ideal_key
from .rooted_translation_bound import adaptive_rooted_translation_bound
from .structural_storage import ProofStorage,ProofProgress,optional_proof


def apply(cols,x,div,q):
    out=[0]*len(div)
    for j,v in enumerate(x):
        if v:
            a=v//div[j]
            for i,b in enumerate(cols[j]):out[i]=(out[i]+a*b)%q
    return tuple(out)


def add(x,y,q):return tuple((a+b)%q for a,b in zip(x,y))
def sub(x,y,q):return tuple((a-b)%q for a,b in zip(x,y))
def identity_columns(div):return tuple(tuple(d if i==j else 0 for i in range(len(div))) for j,d in enumerate(div))


def inverse_columns(cols,div,q,check):
    r=len(div);identity=identity_columns(div)
    if cols==identity:return identity
    flat=tuple(cols[j][i] for i in range(r) for j in range(r))
    _,diag,U,_,V=_modular_reduce(flat,r,q,check,transform=True,column_transform=True)
    if prod(q//gcd(q,d) for d in diag)!=prod(q//d for d in div):return None
    inverse=[]
    for target in identity:
        check();y=_solve(q,diag,U,V,target,check)
        if y is None:raise RuntimeError("MODULAR_AFFINE_INVERSE")
        x=tuple(a*d%q for a,d in zip(y,div))
        if apply(cols,x,div,q)!=target:raise RuntimeError("MODULAR_AFFINE_INVERSE")
        inverse.append(x)
    inverse=tuple(inverse)
    if any(apply(inverse,v,div,q)!=e for v,e in zip(cols,identity)):
        raise RuntimeError("MODULAR_AFFINE_INVERSE_INTERTWINER")
    return inverse


@dataclass(frozen=True)
class ModularAffineChart:
    source_digest:str
    modulus:int
    origin:tuple
    active:tuple
    divisors:tuple
    columns:tuple
    biases:tuple
    inverses:tuple
    lower_bound:int

    @property
    def domain(self):return prod(self.modulus//d for d in self.divisors)

    def encode(self,state):
        q=self.modulus
        if len(state)!=len(self.origin) or any(type(x) is not int or not 0<=x<q for x in state):
            raise ValueError("MODULAR_AFFINE_PHYSICAL")
        z=tuple((state[i]-self.origin[i])%q for i in self.active)
        if any(v%d for v,d in zip(z,self.divisors)) or self.decode(z)!=list(state):
            raise ValueError("MODULAR_AFFINE_OUTSIDE")
        return z

    def decode(self,z):
        q=self.modulus
        if len(z)!=len(self.divisors) or any(type(v) is not int or not 0<=v<q or v%d for v,d in zip(z,self.divisors)):
            raise ValueError("MODULAR_AFFINE_DIGIT")
        out=list(self.origin)
        for i,v in zip(self.active,z):out[i]=(out[i]+v)%q
        return out

    def evidence(self):
        return dict(source_graph_sha256=self.source_digest,modulus=self.modulus,
                    physical_elements=len(self.origin),ideal_digits=len(self.divisors),
                    ideal_orders=[self.modulus//d for d in self.divisors],
                    reachable_lower_bound=self.lower_bound,hull_states=self.domain)


@optional_proof
def _compile_modular_box(graph,check):
    if graph.action_kind!="matrix":return None
    action=graph._data["action"];q=action["generators"][0]["modulo"];origin=tuple(graph.start)
    if q<2 or any(g["modulo"]!=q for g in action["generators"]) or any(not 0<=x<q for x in origin):return None
    storage=ProofStorage(check);check=storage.check
    n,c=action["rows"],action["cols"];w=n*c;labels=[]
    # Host chart does not impose the native wire-width restriction.
    # For odd factors, signed wrapping must not change the residue.
    for g in action["generators"]:
        check();rows=[];matrix=g["matrix"]
        for i in range(n):
            check();raw=matrix[i*n:(i+1)*n]
            if q&(q-1) and sum(map(abs,raw))*(q-1)>I64_MAX:return None
            row=tuple((j,a%q) for j,a in enumerate(raw) if a%q)
            delta=tuple((j,a) for j,x in enumerate(raw) if (a:=(x-int(i==j))%q))
            for col in range(c):
                check();b=(sum(a*origin[j*c+col] for j,a in row)-origin[i*c+col])%q
                terms=tuple((j*c+col,a) for j,a in delta)
                if b or terms:
                    storage.retain(getsizeof(terms)+len(terms)*(getsizeof((0,0))+2*getsizeof(q)+storage.pointer)+4*storage.pointer)
                    rows.append((i*c+col,b,terms))
        labels.append(tuple(rows))
    ideal=least_ideal_key(q,w,labels,check)
    active=tuple(i for i,d in enumerate(ideal.divisors) if d<q);div=tuple(ideal.divisors[i] for i in active)
    if not active:return None
    indices={i:j for j,i in enumerate(active)};r=len(div)
    identity=identity_columns(div);columns=[];biases=[];pure=shared=False
    storage.fits(len(labels)*r*r*(storage.pointer+getsizeof(q)))
    for rows in labels:
        check();col=[list(v) for v in identity];bias=[0]*r
        for i,b,terms in rows:
            j=indices.get(i)
            if j is None:
                if b or any(a*ideal.divisors[k]%q for k,a in terms):raise RuntimeError("MODULAR_AFFINE_FIXED_CLOSURE")
                continue
            if b%div[j]:raise RuntimeError("MODULAR_AFFINE_BIAS_CLOSURE")
            bias[j]=b
            for k,a in terms:
                s=indices.get(k)
                if s is None:continue
                col[s][j]=(col[s][j]+a*div[s])%q
                if col[s][j]%div[j]:raise RuntimeError("MODULAR_AFFINE_LINEAR_CLOSURE")
        cols=tuple(tuple(v) for v in col);b=tuple(bias)
        columns.append(cols);biases.append(b)
        if cols==identity:pure=pure or any(b)
        else:shared=True
    if not pure or not shared:return None
    inverses=[]
    for cols in columns:
        check();inverse=inverse_columns(cols,div,q,check)
        if inverse is None:return None
        inverses.append(inverse)
    bound=adaptive_rooted_translation_bound(q,ideal.divisors,labels,check)
    lower=1 if bound is None else bound.count
    return ModularAffineChart(graph.digest(),q,origin,active,div,tuple(columns),tuple(biases),tuple(inverses),lower)


@dataclass(frozen=True)
class _ProjectedModularChart:
    parent:object
    box:ModularAffineChart
    def __getattr__(self,name):return getattr(self.box,name)
    def encode(self,state):return self.box.encode(self.parent.encode(state))
    def decode(self,z):return self.parent.decode(self.box.decode(z))
    def evidence(self):
        result=self.box.evidence()
        result["source_graph_sha256"]=self.parent.source_digest
        result["rooted_module_projection"]=self.parent.proof()
        return result


@optional_proof
def compile_modular_affine_chart(graph,check):
    chart=_compile_modular_box(graph,check)
    if chart is not None:return chart
    if graph.action_kind!="matrix":return None
    from time import monotonic
    from .rooted_flat_module import compile_rooted_flat_module
    remaining=getattr(check,"remaining_seconds",None)
    deadline=None if remaining is None else monotonic()+max(0.,remaining())
    parent=compile_rooted_flat_module(graph,deadline)
    if parent is None:return None
    check();box=_compile_modular_box(parent.graph,check)
    return None if box is None else _ProjectedModularChart(parent,box)
