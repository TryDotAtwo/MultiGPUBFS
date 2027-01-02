"""Experimental exact composition of rooted sparse charts over CRT factors.

No GPU admission is implied. A composite chart's uniform q-digit slots are
restricted by zero padding in missing primary components.
"""
from dataclasses import dataclass
from collections import deque
from math import prod
from sys import getsizeof
from struct import unpack_from
from time import monotonic

from .affine_coordinates import AffineBudgetExceeded
from .graph_definition import GraphDefinition,I64_MAX
from .structural_storage import ProofStorage,ProofUnavailable,optional_proof
from .rooted_translation_bound import adaptive_rooted_translation_bound,TranslationBound
from .rooted_sparse_packed import compile_rooted_sparse_certificate


def primary_factors(q,check=lambda:None):
    """Pairwise coprime maximal prime-power factors; exact trial division."""
    out=[];d=2
    while d*d<=q:
        check();power=1
        while q%d==0:q//=d;power*=d
        if power>1:out.append(power)
        d=3 if d==2 else d+2
    if q>1:out.append(q)
    return tuple(out)


def _chart(proof):
    q,r,w=proof["prime"],proof["rank_digits"],proof["original_elements"]
    raw=bytes.fromhex(proof["rooted_program"]);at=0
    def read():
        nonlocal at
        v=unpack_from("<I",raw,at)[0];at+=4;return v
    origin=tuple(read() for _ in range(w))
    if proof["schema"]==2:
        mapping=[r]*w
        for i in range(r):mapping[read()]=i
    else:mapping=[read() for _ in range(w)]
    labels=[]
    for _ in proof["original_generators"]:
        rows=[]
        for _ in range(read()):
            row,bias,k=read(),read(),read()
            rows.append((row,bias,tuple((read(),read()) for _ in range(k))))
        labels.append(tuple(rows))
    if at!=len(raw):raise ValueError("ROOTED_CRT_SHAPE")
    return q,r,origin,tuple(mapping),tuple(labels)


def _primary_chart(source,p,check):
    """Project the already certified source chart; no physical rescan."""
    _,r,origin,mapping,labels=source
    variable=set();deps=[set() for _ in range(r)]
    projected=[]
    for rows in labels:
        check();out={}
        for i,b,terms in rows:
            b%=p
            terms=tuple((j,a%p) for j,a in terms if a%p)
            if b:variable.add(i)
            for j,_ in terms:deps[j].add(i)
            if b or terms:out[i]=(b,terms)
        projected.append(out)
    queue=deque(variable)
    while queue:
        check()
        for i in deps[queue.popleft()]:
            if i not in variable:variable.add(i);queue.append(i)
    pivots=tuple(sorted(variable));rank=len(pivots)
    if not rank:return p,0,tuple(x%p for x in origin),(0,)*len(origin),tuple(() for _ in labels)
    indices={i:j for j,i in enumerate(pivots)}
    comp_mapping=tuple(indices.get(i,rank) for i in mapping)
    rows_list=[]
    for rows in projected:
        check();out={}
        for i in pivots:
            b,terms=rows.get(i,(0,()))
            terms=tuple((indices[j],a) for j,a in terms if j in indices)
            if b or terms:out[indices[i]]=(b,terms)
        rows_list.append(out)

    def component(classes,count):
        # All physical variables remain individually available in the
        # support chart if no strict synchrony reduction exists.
        reps={}
        for i,z in enumerate(classes):
            if z:reps.setdefault(z,i)
        new_mapping=tuple(classes[i]-1 if i<rank and classes[i] else count for i in comp_mapping)
        moves=[]
        for rows in rows_list:
            check();out=[]
            for z,i in reps.items():
                b,terms=signature(classes,i,rows)
                sums=dict(terms);sums[z]=(sums.get(z,0)-1)%p
                terms=tuple(sorted((j-1,a) for j,a in sums.items() if a))
                if b or terms:out.append((z-1,b,terms))
            moves.append(tuple(out))
        return p,count,tuple(x%p for x in origin),new_mapping,tuple(moves)

    def signature(classes,i,rows):
        b,terms=rows.get(i,(0,()))
        sums={}
        if classes[i]:sums[classes[i]]=1
        for j,a in terms:
            z=classes[j]
            if z:sums[z]=(sums.get(z,0)+a)%p
        return b,tuple(sorted((z,a) for z,a in sums.items() if a))

    classes=[0]*rank;count=0
    for rows in rows_list:
        check();ids={};new=[]
        for i,z in enumerate(classes):
            b=rows.get(i,(0,()))[0]
            new.append(0 if z==0 and b==0 else ids.setdefault((z,b),len(ids)+1))
        classes=new;count=len(ids)
        if count==rank:return component(list(range(1,rank+1)),rank)
    while True:
        check();before=count
        for rows in rows_list:
            ids={};new=[]
            for i,z in enumerate(classes):
                check();b,terms=signature(classes,i,rows)
                new.append(0 if z==0 and b==0 and not terms else ids.setdefault((z,b,terms),len(ids)+1))
            classes=new;count=len(ids)
            if count==rank:return component(list(range(1,rank+1)),rank)
        if count==before:return component(classes,count)


@dataclass(frozen=True)
class RootedCRT:
    modulus:int
    ranks:tuple
    factors:tuple
    origin:tuple
    decoder:tuple
    transitions:tuple

    @property
    def rank(self):return max(self.ranks,default=0)

    @property
    def box_size(self):return prod(p**r for p,r in zip(self.factors,self.ranks))

    @property
    def key_bytes(self):return max(1,(self.rank*(self.modulus-1).bit_length()+7)//8)

    def valid(self,z):
        return (len(z)==self.rank and all(type(x)==int and 0<=x<self.modulus for x in z)
                and all(x%p==0 for p,r in zip(self.factors,self.ranks) for x in z[r:]))

    def decode(self,z):
        if not self.valid(z):raise ValueError("ROOTED_CRT_KEY")
        return tuple((v+sum(a*z[j] for j,a in terms))%self.modulus
                     for v,terms in zip(self.origin,self.decoder))

    def step(self,z,g):
        if not self.valid(z):raise ValueError("ROOTED_CRT_KEY")
        out=list(z)
        for i,b,terms in self.transitions[g]:
            out[i]=(z[i]+b+sum(a*z[j] for j,a in terms))%self.modulus
        if not self.valid(out):raise ValueError("ROOTED_CRT_CLOSURE")
        return tuple(out)


@optional_proof
def compile_rooted_crt(graph,deadline=None,*,source=None):
    def check():
        if deadline is not None and monotonic()>=deadline:
            raise AffineBudgetExceeded("AFFINE_COMPILE_DEADLINE")
    if graph.action_kind!="matrix":return None
    q=graph._data["action"]["generators"][0]["modulo"]
    if not 2<=q<1<<31:return None
    factors=primary_factors(q,check)
    if len(factors)<2:return None
    # The source chart checks the canonical root and the actual i64
    # wrap semantics at the full source modulus, before projection.
    if source is None:source=compile_rooted_sparse_certificate(graph,deadline)
    if source is None or source.get("source_graph_digest")!=graph.digest():return None
    # Each component stores at most the original sparse rows and terms.
    # Charge tuple/list/dictionary/scalar objects for source, projection,
    # refinement and the retained component outputs before materializing.
    storage=ProofStorage(check);words=len(source["rooted_program"])//8
    cell=getsizeof(0)+getsizeof((0,0,0))+getsizeof({0:0})+8*storage.pointer
    storage.fits(words*cell*(3+len(factors))+graph.state_elements*cell*len(factors))
    sparse=_chart(source);components=[];ranks=[]
    for p in factors:
        chart=_primary_chart(sparse,p,check)
        components.append(chart);ranks.append(chart[1])
    rank=max(ranks)
    if rank>=source["rank_digits"]:return None
    decoder=[{} for _ in graph.start];labels=[{} for _ in graph.generator_names]
    def add(d,j,x):d[j]=(d.get(j,0)+x)%q
    for p,r,_,mapping,moves in components:
        e=(q//p)*pow(q//p,-1,p)%q
        for i,j in enumerate(mapping):
            if j<r:add(decoder[i],j,e)
        for label,rows in enumerate(moves):
            check()
            for i,b,terms in rows:
                row=labels[label].setdefault(i,{})
                add(row,-1,e*b)
                for j,a in terms:add(row,j,e*a)
    dec=tuple(tuple(sorted((j,a) for j,a in x.items() if a)) for x in decoder)
    trans=tuple(tuple((i,row.get(-1,0),tuple(sorted((j,a) for j,a in row.items() if j>=0 and a)))
         for i,row in sorted(label.items()) if any(row.values())) for label in labels)
    return RootedCRT(q,tuple(ranks),factors,tuple(graph.start),dec,trans)


@dataclass(frozen=True)
class RootedCRTGraph:
    source_digest:str
    graph:GraphDefinition
    chart:RootedCRT
    representatives:tuple
    translation_bound:TranslationBound|None=None

    mode="primary-crt"

    @property
    def hull_size(self):return self.chart.box_size

    @property
    def lower_bound(self):return self.translation_bound.count if self.translation_bound is not None else 1

    @property
    def bits(self):return self.chart.rank*(self.chart.modulus-1).bit_length()

    @property
    def reachable_upper_bound(self):
        b=self.translation_bound
        return b.count if b is not None and b.exact_orbit else self.hull_size

    def decode(self,state):
        if len(state)!=self.chart.rank+1 or type(state[-1]) is not int or state[-1]!=1:
            raise ValueError("ROOTED_CRT_ANCHOR")
        return list(self.chart.decode(state[:-1]))

    def encode(self,state):
        c=self.chart;q=c.modulus
        if len(state)!=len(c.origin) or any(type(x)!=int or not 0<=x<q for x in state):
            raise ValueError("ROOTED_CRT_PHYSICAL")
        z=[0]*c.rank
        for p,reps in zip(c.factors,self.representatives):
            e=(q//p)*pow(q//p,-1,p)%q
            for j,i in enumerate(reps):z[j]=(z[j]+e*(state[i]-c.origin[i]))%q
        result=z+[1]
        if self.decode(result)!=list(state):raise ValueError("ROOTED_CRT_PHYSICAL")
        return result

    def proof(self):
        c=self.chart;bound=self.hull_size
        proof=dict(schema=1,kind="matrix-rooted-crt-v1",original_graph_sha256=self.source_digest,
            native_graph_sha256=self.graph.digest(),original_state_elements=len(c.origin),
            native_state_elements=self.graph.state_elements,hull_states=bound if bound<1<<64 else None,
            factors=list(c.factors),ranks=list(c.ranks),
            decoder=[[[j,a] for j,a in row] for row in c.decoder],
            transitions=[[[i,b,[[j,a] for j,a in terms]] for i,b,terms in rows] for rows in c.transitions])
        if self.translation_bound is not None:
            proof["translation_bound"]=self.translation_bound.proof()
            proof["reachable_lower_bound"]=self.lower_bound
            if self.translation_bound.exact_orbit:proof["reachable_states"]=self.lower_bound
        return proof


def _certify(graph,chart,check,*,translation_mode=None,verify_translation_closure=None,legacy=False):
    """Check an explicit rooted CRT product, not the discovery algorithm.

    Each active slot has a physical representative modulo its primary
    factor. All label identities are tested on independent generators
    of the padded ideal box; this proves closure and labelled injection.
    """
    if graph.action_kind!="matrix":return None
    a=graph._data["action"];n,c=a["rows"],a["cols"];q=chart.modulus;r=chart.rank;w=len(chart.origin)
    if (not 2<=q<1<<31 or tuple(graph.start)!=chart.origin or w!=n*c
            or any(type(x)!=int or not 0<=x<q for x in chart.origin)
            or chart.factors!=primary_factors(q,check) or len(chart.factors)<2
            or len(chart.ranks)!=len(chart.factors)
            or any(type(x)!=int or not 0<=x<w for x in chart.ranks)
            or not 0<r<w or len(chart.decoder)!=w or len(chart.transitions)!=graph.generator_count):
        return None
    def valid_terms(terms):
        last=-1
        for j,x in terms:
            if type(j)!=int or type(x)!=int or not last<j<r or not 0<x<q:return False
            last=j
        return True
    reps=[]
    for p,k in zip(chart.factors,chart.ranks):
        indices={}
        for i,terms in enumerate(chart.decoder):
            check()
            if not valid_terms(terms):return None
            reduced=[(j,x%p) for j,x in terms if x%p]
            if reduced:
                if len(reduced)!=1:return None
                j,x=reduced[0]
                if j>=k or x!=1:return None
                indices.setdefault(j,i)
        if len(indices)!=k:return None
        reps.append(tuple(indices[j] for j in range(k)))
    ideals=tuple(prod(p for p,k in zip(chart.factors,chart.ranks) if j>=k) for j in range(r))
    storage=ProofStorage(check);width=r+1
    # Native action materializes dense rows under the existing ABI. Charge
    # matrix containers and scalar objects, plus one sparse verification row.
    storage.fits(graph.generator_count*width*width*(getsizeof(q)+storage.pointer)*3
                 +width*(getsizeof(0)+getsizeof({0:0})+storage.pointer))
    def center(x):
        x%=q
        return x-q if 2*x>q else x
    def add(row,j,x):row[j]=(row.get(j,0)+x)%q
    native=[]
    for g,rows in zip(a["generators"],chart.transitions):
        check()
        if g["modulo"]!=q:return None
        # Existing physical dot-products wrap signed i64 *before* mod.
        # This proof uses ring arithmetic only under the original no-wrap
        # condition (the CRT case is not a power of two).
        if any(sum(map(abs,g["matrix"][i*n:(i+1)*n]))*(q-1)>I64_MAX for i in range(n)):return None
        mat=[{i:1} for i in range(r)];bias=[0]*r;last=-1
        for i,b,terms in rows:
            if type(i)!=int or type(b)!=int or not last<i<r or not 0<=b<q or not valid_terms(terms) or not (b or terms):
                return None
            last=i;bias[i]=b
            for j,x in terms:add(mat[i],j,x)
        for i,row in enumerate(mat):
            if bias[i]%ideals[i] or any(x*ideals[j]%ideals[i] for j,x in row.items()):return None
        for i,terms in enumerate(chart.decoder):
            check();row,col=divmod(i,c)
            left={};right={};delta=-chart.origin[i]
            for k,v in enumerate(g["matrix"][row*n:(row+1)*n]):
                if not v%q:continue
                src=k*c+col;delta+=v*chart.origin[src]
                for j,x in chart.decoder[src]:add(left,j,v*x)
            db=0
            for j,x in terms:
                db+=x*bias[j]
                for k,v in mat[j].items():add(right,k,x*v)
            if (delta-db)%q or any((left.get(j,0)-right.get(j,0))*ideals[j]%q
                                          for j in left.keys()|right.keys()):return None
        # Append fixed affine anchor at the end of every row.
        dense=[v for i,row in enumerate(mat) for v in (*(center(row.get(j,0)) for j in range(r)),center(bias[i]))]+[0]*r+[1]
        if any(sum(map(abs,dense[i*width:(i+1)*width]))*(q-1)>I64_MAX for i in range(width)):return None
        native.append((dense,q))
    lower=None
    if not legacy:
        # Separate reachable certificate, not an assumption about density.
        try:lower=adaptive_rooted_translation_bound(q,ideals,chart.transitions,check,mode=translation_mode,
            verify_closure=verify_translation_closure)
        except (ProofUnavailable,MemoryError):
            if translation_mode is not None:raise
    expected=graph._data["expected_max_unique_states"]
    bound=lower.count if lower is not None and lower.exact_orbit else chart.box_size
    if expected is not None:bound=min(bound,expected)
    low=GraphDefinition.matrix(width,1,native,[0]*r+[1],generator_names=graph.generator_names,
                               expected_max_unique_states=bound if bound<1<<64 else None)
    return RootedCRTGraph(graph.digest(),low,chart,tuple(reps),lower)


@optional_proof
def compile_rooted_crt_graph(graph,deadline=None,*,source=None):
    def check():
        if deadline is not None and monotonic()>=deadline:raise ProofUnavailable("ROOTED_CRT_DEADLINE")
    try:
        chart=compile_rooted_crt(graph,deadline,source=source)
        return None if chart is None else _certify(graph,chart,check)
    except AffineBudgetExceeded:return None


@optional_proof
def restore_rooted_crt_graph(graph,supplied):
    if (not isinstance(supplied,dict) or supplied.get("kind")!="matrix-rooted-crt-v1"
            or graph.action_kind!="matrix"):return None
    try:
        q=graph._data["action"]["generators"][0]["modulo"]
        factors=tuple(supplied["factors"]);ranks=tuple(supplied["ranks"])
        if any(type(x)!=int or x<0 or x>graph.state_elements for x in ranks):return None
        if (not isinstance(supplied["decoder"],list) or len(supplied["decoder"])!=graph.state_elements
                or not isinstance(supplied["transitions"],list) or len(supplied["transitions"])!=graph.generator_count
                or not 1<=len(factors)==len(ranks)):return None
        r=max(ranks,default=0)
        if (any(not isinstance(row,list) or len(row)>r for row in supplied["decoder"])
                or any(not isinstance(rows,list) or len(rows)>r for rows in supplied["transitions"])):
            return None
        # The serialized payload is already resident. Bound temporary
        # tuple copies by its actual nested row lengths before copying.
        count=sum(map(len,supplied["decoder"]))
        for rows in supplied["transitions"]:
            for item in rows:
                if not isinstance(item,list) or len(item)!=3 or not isinstance(item[2],list) or len(item[2])>r:
                    return None
                count+=1+len(item[2])
        storage=ProofStorage(lambda:None)
        storage.fits(count*(getsizeof((0,0,0))+getsizeof(0)*3+4*storage.pointer))
        dec=tuple(tuple(tuple(v) for v in row) for row in supplied["decoder"])
        trans=tuple(tuple((i,b,tuple(tuple(v) for v in terms)) for i,b,terms in rows)
                    for rows in supplied["transitions"])
        c=RootedCRT(q,ranks,factors,tuple(graph.start),dec,trans)
        supplied_bound=supplied.get("translation_bound")
        if supplied_bound is not None and (not isinstance(supplied_bound,dict)
                or supplied_bound.get("mode") not in ("axis","subgroup","normal")
                or type(supplied_bound.get("exact_orbit")) is not bool):return None
        p=_certify(graph,c,lambda:None,
            translation_mode=supplied_bound["mode"] if supplied_bound is not None else None,
            verify_translation_closure=supplied_bound["exact_orbit"] if supplied_bound is not None else None,
            legacy=supplied_bound is None)
        return p if p is not None and p.proof()==supplied else None
    except (KeyError,TypeError,ValueError,OverflowError):return None
