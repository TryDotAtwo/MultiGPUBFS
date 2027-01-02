"""Exact sparse block displacement modules over the checked rooted ring.

Unlike a common row-module chart, this construction may couple rows
and columns. It works on the labelled sparse displacement program,
then independently certifies the physical intertwiner. Component
splitting uses the actual dependency and bias-support hypergraph.
"""
from dataclasses import dataclass
from math import gcd,prod
from sys import getsizeof
from time import monotonic

from .affine_coordinates import AffineBudgetExceeded
from .future_image_credit import ModuleBasis,_concat
from .incoming_credit import _modular_reduce
from .graph_definition import GraphDefinition,I64_MAX
from .rooted_ideal_key import least_ideal_key
from .rooted_crt_coordinates import _chart
from .rooted_sparse_packed import compile_rooted_sparse_certificate
from .rooted_translation_bound import adaptive_rooted_translation_bound,TranslationBound
from .structural_storage import ProofStorage,ProofUnavailable,optional_proof


def _add(row,j,v,q):
    x=(row.get(j,0)+v)%q
    if x:row[j]=x
    else:row.pop(j,None)


def _compose(a,b,q):
    out={}
    for i,v in a:
        for j,x in b[i]:_add(out,j,v*x,q)
    return tuple(sorted(out.items()))


def _components(q,ideals,labels,check):
    """Each actual delta operator is block diagonal on the ideal box.

    The bias of a label can be spread over several coordinates but then
    all its nonzero support is in the same block. Consequently the least
    generated invariant module is the direct product of block modules,
    not merely contained in that product.
    """
    r=len(ideals);parent=list(range(r));size=[1]*r
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=root(i),root(j)
        if a==b:return
        if size[a]<size[b]:a,b=b,a
        parent[b]=a;size[a]+=size[b]
    for rows in labels:
        check();first=None
        for i,b,terms in rows:
            if b:
                if first is None:first=i
                else:union(first,i)
            for j,a in terms:
                if i!=j and a*ideals[j]%q:union(i,j)
    groups={}
    for i,d in enumerate(ideals):
        if d<q:groups.setdefault(root(i),[]).append(i)
    membership={i:k for k,block in enumerate(groups.values()) for i in block}
    block_rows=[{} for _ in groups]
    for label,rows in enumerate(labels):
        check()
        for i,b,terms in rows:
            if i not in membership:continue
            k=membership[i]
            nonzero=tuple((j,a) for j,a in terms if a*ideals[j]%q)
            if any(membership.get(j)!=k for j,_ in nonzero):raise ValueError("FLAT_MODULE_BLOCK")
            if b or nonzero:block_rows[k].setdefault(label,[]).append((i,b,nonzero))
    return tuple(tuple(x) for x in groups.values()),tuple(block_rows)


def _block_chart(q,block,ideals,rows,storage,check):
    n=len(block);idx={j:i for i,j in enumerate(block)}
    ds=tuple(ideals[j] for j in block)
    identity=tuple(((j,1),) for j in block)
    local_identity=tuple(((j,1),) for j in range(n))
    if n==1:return identity,local_identity,ds
    # Each group receives only its own nonzero bias vectors. Batch
    # seed columns, then add sparse images to the exact compressed span.
    moves=[];seeds=set();axes=[q]*n
    for label in rows.values():
        check();b={idx[i]:v for i,v,_ in label if v}
        if b:
            seeds.add(tuple(sorted(b.items())))
            if len(b)==1:
                i,v=next(iter(b.items()));axes[i]=gcd(axes[i],v)
        terms=tuple((idx[i],tuple((idx[j],a) for j,a in t)) for i,_,t in label if t)
        if terms:moves.append(terms)
    if not seeds:raise ValueError("FLAT_MODULE_ROOT")
    if tuple(axes)==ds:return identity,local_identity,ds
    storage.fits((n*(len(seeds)+10*n)+len(seeds)*n)*(storage.pointer+getsizeof(q)))
    source=tuple(dict(b) for b in sorted(seeds))
    module=ModuleBasis.compile(tuple(b.get(i,0) for i in range(n) for b in source),n,len(source),q,check)
    ceiling=prod(q//d for d in ds)
    while module.image.cardinality<ceiling:
        old=module.image.cardinality
        for terms in moves:
            check();lookup=dict(terms);m=module.columns
            values=tuple(sum(a*module.values[j*m+k] for j,a in lookup.get(i,()))%q
                         for i in range(n) for k in range(m))
            if module.image.contains(values,m,check):continue
            before=module.image.cardinality
            raw=ModuleBasis(values,m,module.image)
            module=ModuleBasis.compile(_concat(module,raw,n),n,m+raw.columns,q,check)
            if not before<module.image.cardinality<=ceiling:raise ValueError("FLAT_MODULE_CARDINALITY")
            if module.image.cardinality==ceiling:break
        if module.image.cardinality==old:break
    if module.image.cardinality==ceiling:return identity,local_identity,ds
    # Independent chart coordinates of the actual module via the
    # unimodular left transformation and its inverse.
    _,diag,U,W=_modular_reduce(module.values,n,q,check,columns=module.columns,transform=True,basis=True)
    active=tuple(i for i,x in enumerate(diag) if gcd(q,x)<q)
    div=tuple(gcd(q,diag[i]) for i in active)
    if prod(q//d for d in div)!=module.image.cardinality:raise ValueError("FLAT_MODULE_DIAGONAL")
    p=tuple(tuple((block[j],U[i][j]) for j in range(n) if U[i][j]) for i in active)
    # Decoder row local digit IDs, not source physical IDs.
    d=tuple(tuple((j,W[i][k]) for j,k in enumerate(active) if W[i][k]) for i in range(n))
    return p,d,div


@dataclass(frozen=True)
class RootedFlatModuleGraph:
    source_digest:str
    graph:GraphDefinition
    modulus:int
    origin:tuple
    projection:tuple
    decoder:tuple
    divisors:tuple
    translation_bound:TranslationBound|None=None

    mode="rooted-flat-module"

    @property
    def lower_bound(self):return self.translation_bound.count if self.translation_bound is not None else 1

    @property
    def reachable_upper_bound(self):
        b=self.translation_bound
        return b.count if b is not None and b.exact_orbit else self.hull_size

    @property
    def hull_size(self):return prod(self.modulus//d for d in self.divisors)

    @property
    def bits(self):return sum((self.modulus//d-1).bit_length() for d in self.divisors)

    def decode(self,state):
        q=self.modulus
        if (len(state)!=len(self.divisors)+1 or type(state[-1]) is not int or state[-1]!=1
                or any(type(x)!=int or not 0<=x<q or x%d for x,d in zip(state,self.divisors))):
            raise ValueError("FLAT_MODULE_KEY")
        return [(v+sum(a*state[j] for j,a in row))%q for v,row in zip(self.origin,self.decoder)]

    def encode(self,state):
        q=self.modulus
        if len(state)!=len(self.origin) or any(type(x)!=int or not 0<=x<q for x in state):
            raise ValueError("FLAT_MODULE_PHYSICAL")
        values=[sum(a*(state[j]-self.origin[j]) for j,a in row)%q for row in self.projection]+[1]
        if self.decode(values)!=list(state):raise ValueError("FLAT_MODULE_PHYSICAL")
        return values

    def proof(self):
        bound=self.hull_size
        out=dict(schema=1,kind="matrix-rooted-flat-module-v1",original_graph_sha256=self.source_digest,
            native_graph_sha256=self.graph.digest(),original_state_elements=len(self.origin),
            native_state_elements=self.graph.state_elements,hull_states=bound if bound<1<<64 else None,
            divisors=list(self.divisors),projection=[[[j,a] for j,a in row] for row in self.projection],
            decoder=[[[j,a] for j,a in row] for row in self.decoder])
        if self.translation_bound is not None:
            out["translation_bound"]=self.translation_bound.proof()
            out["reachable_lower_bound"]=self.lower_bound
            if self.translation_bound.exact_orbit:out["reachable_states"]=self.lower_bound
        return out


def _certify(graph,P,D,divisors,check,*,translation_mode=None,verify_closure=None,legacy=False):
    if graph.action_kind!="matrix":return None
    act=graph._data["action"];n,c=act["rows"],act["cols"];w=n*c;root=tuple(graph.start)
    q=act["generators"][0]["modulo"];r=len(divisors)
    if (not 2<=q<1<<31 or not 0<r<=256 or len(P)!=r or len(D)!=w or
        any(type(x)!=int or not 0<=x<q for x in root) or
        any(type(d)!=int or not 1<=d<q or q%d for d in divisors)):return None
    def valid(rows,width):
        for row in rows:
            last=-1
            for j,a in row:
                if type(j)!=int or type(a)!=int or not last<j<width or not 0<a<q:return False
                last=j
        return True
    if not valid(P,w) or not valid(D,r):return None
    storage=ProofStorage(check);cell=storage.pointer+getsizeof(q)
    storage.fits((len(act["generators"])*(r+1)**2+3*w*r+3*r*r+w+r)*cell)
    # P D = I on the actual ideal domain. This is independent
    # of the particular discovery algorithm and proves injective decoding.
    for i,row in enumerate(P):
        check();v=dict(_compose(row,D,q));_add(v,i,-1,q)
        if any(a*divisors[j]%q for j,a in v.items()):return None
    native=[];program=[]
    for g in act["generators"]:
        check();A=g["matrix"]
        if g["modulo"]!=q:return None
        if q&(q-1) and any(sum(map(abs,A[i*n:(i+1)*n]))*(q-1)>I64_MAX for i in range(n)):return None
        # Physical A D and A root-root. Exploit physical column layout;
        # do not construct a flattened w-by-w physical matrix.
        AD=[];b=[]
        for i in range(w):
            check();row,col=divmod(i,c)
            terms=tuple((k*c+col,A[row*n+k]%q) for k in range(n) if A[row*n+k]%q)
            AD.append(_compose(terms,D,q))
            b.append((sum(a*root[j] for j,a in terms)-root[i])%q)
        B=tuple(_compose(row,AD,q) for row in P)
        u=tuple(sum(a*b[j] for j,a in row)%q for row in P)
        for i,row in enumerate(B):
            if u[i]%divisors[i] or any(a*divisors[j]%divisors[i] for j,a in row):return None
        # D B = A D on every source ideal generator; D u=b.
        for i,row in enumerate(D):
            check();v=dict(AD[i])
            for j,a in _compose(row,B,q):_add(v,j,-a,q)
            if (any(a*divisors[j]%q for j,a in v.items())
                    or (sum(a*u[j] for j,a in row)-b[i])%q):return None
        def center(x):return x-q if x>q//2 else x
        mat=[]
        for i,row in enumerate(B):
            d=dict(row);mat.extend(center(d.get(j,0)) for j in range(r));mat.append(center(u[i]))
        mat.extend([0]*r+[1])
        if q&(q-1) and any(sum(map(abs,mat[i*(r+1):(i+1)*(r+1)]))*(q-1)>I64_MAX for i in range(r+1)):return None
        native.append((mat,q))
        if not legacy:
            storage.retain(sum(getsizeof((0,0,()))+len(row)*(getsizeof((0,0))+getsizeof(q)+storage.pointer)+2*storage.pointer for row in B))
            rows=[]
            for i,row in enumerate(B):
                d=dict(row);_add(d,i,-1,q)
                if u[i] or d:rows.append((i,u[i],tuple(sorted(d.items()))))
            program.append(tuple(rows))
    translation=None
    if not legacy:
        try:translation=adaptive_rooted_translation_bound(q,divisors,program,check,
                mode=translation_mode,verify_closure=verify_closure)
        except (ProofUnavailable,MemoryError):
            if translation_mode is not None:raise
    bound=translation.count if translation is not None and translation.exact_orbit else prod(q//d for d in divisors)
    old=graph._data["expected_max_unique_states"]
    if old is not None:bound=min(bound,old)
    target=GraphDefinition.matrix(r+1,1,native,[0]*r+[1],generator_names=graph.generator_names,
                                  expected_max_unique_states=bound if bound<1<<64 else None)
    return RootedFlatModuleGraph(graph.digest(),target,q,root,P,D,divisors,translation)


@optional_proof
def compile_rooted_flat_module(graph,deadline=None,*,source=None):
    def check():
        if deadline is not None and monotonic()>=deadline:raise ProofUnavailable("FLAT_MODULE_DEADLINE")
    try:
        if source is None:source=compile_rooted_sparse_certificate(graph,deadline)
        if (source is None or source["schema"] not in (2,3)
                or source.get("source_graph_digest")!=graph.digest()):return None
        storage=ProofStorage(check)
        words=len(source["rooted_program"])//8
        storage.fits(words*(getsizeof((0,0,0))+getsizeof({0:0})+4*getsizeof(0)+8*storage.pointer))
        q,r,origin,mapping,labels=_chart(source)
        if not r:return None
        ideal=least_ideal_key(q,r,labels,check)
        # No correlations are possible when every active coordinate is
        # its own connected component and the coordinate-wise hull is known.
        storage.refresh()
        # Components and retained local programs fit in the checked
        # source-size allocation; account their actual sparse rows before
        # subsequent scratch reservations.
        blocks,rows=_components(q,ideal.divisors,labels,check)
        storage.retain(sum(getsizeof(block)+len(block)*storage.pointer for block in blocks)
            +sum(getsizeof(group)+sum(getsizeof(row)+len(row)*(getsizeof((0,0,()))+storage.pointer)
                    +sum(getsizeof(t)+len(t)*(getsizeof((0,0))+storage.pointer) for _,_,t in row)
                    for row in group.values()) for group in rows))
        if all(len(b)==1 for b in blocks):return None
        P=[];D=[() for _ in range(r)];div=[]
        for block,block_rows in zip(blocks,rows):
            check()
            p,d,ds=_block_chart(q,block,ideal.divisors,block_rows,storage,check)
            storage.retain(sum(getsizeof(row)+len(row)*(getsizeof((0,0))+2*getsizeof(q)+storage.pointer)
                               for row in (*p,*d))+len(ds)*(getsizeof(q)+storage.pointer))
            at=len(div);P.extend(p);div.extend(ds)
            for i,row in zip(block,d):D[i]=tuple((at+j,a) for j,a in row)
        bits=sum((q//d-1).bit_length() for d in div)
        if (max(1,(bits+7)//8)>=ideal.key_bytes
                and len(div)>=sum(d<q for d in ideal.divisors)):return None
        # Physical mapper from checked support/synchrony chart.
        reps={}
        for i,j in enumerate(mapping):
            if j<r:reps.setdefault(j,i)
        projection=tuple(tuple(sorted((reps[j],a) for j,a in row)) for row in P)
        decoder=tuple(D[j] if j<r else () for j in mapping)
        return _certify(graph,projection,decoder,tuple(div),check)
    except AffineBudgetExceeded:return None


@optional_proof
def restore_rooted_flat_module(graph,supplied):
    if not isinstance(supplied,dict) or supplied.get("kind")!="matrix-rooted-flat-module-v1":return None
    try:
        p0,d0,div=supplied["projection"],supplied["decoder"],supplied["divisors"]
        if (not isinstance(p0,list) or not isinstance(d0,list) or not isinstance(div,list)
                or len(div)>256 or len(p0)!=len(div) or len(d0)!=graph.state_elements
                or any(not isinstance(row,list) or len(row)>graph.state_elements for row in p0)
                or any(not isinstance(row,list) or len(row)>len(div) for row in d0)):return None
        storage=ProofStorage(lambda:None)
        storage.fits(sum(len(row) for row in p0+d0)*(getsizeof((0,0))+2*storage.pointer))
        P=tuple(tuple(tuple(v) for v in row) for row in p0)
        D=tuple(tuple(tuple(v) for v in row) for row in d0)
        ds=tuple(div)
        bound=supplied.get("translation_bound")
        if bound is not None and (not isinstance(bound,dict) or bound.get("mode") not in ("axis","subgroup","normal")
                or type(bound.get("exact_orbit")) is not bool):return None
        p=_certify(graph,P,D,ds,lambda:None,translation_mode=bound["mode"] if bound else None,
                   verify_closure=bound["exact_orbit"] if bound else None,legacy=bound is None)
        return p if p is not None and p.proof()==supplied else None
    except (KeyError,TypeError,ValueError,OverflowError):return None
