"""Exact packed binary rooted hull of any finite-symbol position permutation.

Use bit planes for an injective symbol code, sparse byte-bit permutation,
and an insertion-order triangular basis. Each induced label column is
known when its image is first acquired: later pivots never rewrite it.
A generation witness for every basis vector certifies the *least*
invariant displacement span, not just an arbitrary invariant box.
"""
from dataclasses import dataclass
from functools import cached_property
from time import monotonic
from sys import getsizeof

from .graph_definition import GraphDefinition
from .structural_storage import ProofStorage,ProofProgress,ProofUnavailable,optional_proof


def _inverse(move,check):
    n=len(move);out=[0]*n;seen=bytearray(n)
    for dest,src in enumerate(move):
        check()
        if type(src) is not int or not 0<=src<n or seen[src]:raise ValueError("BINARY_PERMUTATION_LABEL")
        seen[src]=1;out[src]=dest
    return tuple(out)


def _apply_bits(value,inverse,n,planes,check):
    width=n*planes;raw=value.to_bytes((width+7)//8,"little");out=bytearray(len(raw))
    for j,byte in enumerate(raw):
        check()
        while byte:
            low=byte&-byte;bit=8*j+low.bit_length()-1;byte^=low
            plane,source=divmod(bit,n);dest=plane*n+inverse[source]
            out[dest>>3]|=1<<(dest&7)
    return int.from_bytes(out,"little")


def _symbol_pack(state,codes,planes,check):
    n=len(state);raw=bytearray((n*planes+7)//8)
    for j,x in enumerate(state):
        check()
        if type(x) is not int or x not in codes:raise ValueError("BINARY_PERMUTATION_SYMBOL")
        value=codes[x]
        while value:
            bit=value&-value;value^=bit
            at=(bit.bit_length()-1)*n+j;raw[at>>3]|=1<<(at&7)
    return int.from_bytes(raw,"little")


def _xor_columns(mask,basis):
    out=0
    while mask:
        bit=mask&-mask;mask^=bit;out^=basis[bit.bit_length()-1]
    return out


def _reduce(value,basis,pivots):
    coefficients=0
    while value:
        pivot=value.bit_length()-1;j=pivots.get(pivot)
        if j is None:return None
        coefficients^=1<<j;value^=basis[j]
    return coefficients



def _decode_symbols(value,symbols,n,planes):
    raw=value.to_bytes((n*planes+7)//8,"little");out=[]
    for i in range(n):
        code=0
        for p in range(planes):
            j=p*n+i;code|=((raw[j>>3]>>(j&7))&1)<<p
        if code>=len(symbols):raise ValueError("BINARY_PERMUTATION_UNUSED_SYMBOL")
        out.append(symbols[code])
    return out


def decode_binary_hull_state(state,proof):
    """Decode a previously verified path certificate's compact row."""
    if proof.get("schema")!=1 or proof.get("kind")!="permutation-rooted-binary-span-v1":
        raise ValueError("BINARY_PERMUTATION_PATH_PROOF")
    symbols=tuple(proof["symbols"]);n=proof["original_state_elements"];planes=proof["planes"]
    basis=tuple(int(v,16) for v in proof["basis"]);origin=int(proof["origin"],16)
    r=len(basis)
    if (type(n) is not int or n<=0 or planes!=(len(symbols)-1).bit_length()
            or len(state)!=r+1 or proof["native_state_elements"]!=len(state)
            or any(type(x) is not int or x not in (0,1) for x in state) or state[-1]!=1
            or len(symbols)!=len(set(symbols)) or not 0<=origin<1<<(n*planes)
            or any(not 0<v<1<<(n*planes) for v in basis)):
        raise ValueError("BINARY_PERMUTATION_PATH_LAYOUT")
    mask=sum(x<<i for i,x in enumerate(state[:-1]))
    return _decode_symbols(origin^_xor_columns(mask,basis),symbols,n,planes)


def raw_path_geometry_dominates(chart,baseline):
    """Strict raw row-byte gain and no immutable descriptor expansion.

    Mirrors Rust generic_distributed_run::graph_bytes and
    generic_memory::preferred_state_bytes. This is a static memory
    comparison, not a device admission or throughput prediction.
    """
    if baseline.action_kind!="permutation":return False
    from .memory_admission import permutation_state_bytes
    old=baseline.state_elements;new=chart.graph.state_elements
    return (8*new<old*permutation_state_bytes(baseline)
            and 8*new*new+4<=4*old)

@dataclass(frozen=True)
class PermutationBinaryHull:
    source_digest:str
    graph:GraphDefinition
    symbols:tuple
    original_width:int
    planes:int
    origin:int
    basis:tuple
    biases:tuple
    columns:tuple
    witnesses:tuple
    translation_rank:int

    mode="permutation-rooted-binary-span"

    @property
    def bits(self):return len(self.basis)
    @property
    def hull_size(self):return 1<<self.bits
    @property
    def full_orbit(self):return self.translation_rank==self.bits
    @property
    def lower_bound(self):return max(self.bits+1,1<<self.translation_rank)
    @property
    def reachable_upper_bound(self):return self.hull_size

    @cached_property
    def pivots(self):return {v.bit_length()-1:j for j,v in enumerate(self.basis)}
    @cached_property
    def codes(self):return {x:i for i,x in enumerate(self.symbols)}

    def encode(self,state):
        if len(state)!=self.original_width:raise ValueError("BINARY_PERMUTATION_WIDTH")
        bits=_symbol_pack(state,self.codes,self.planes,lambda:None)^self.origin
        c=_reduce(bits,self.basis,self.pivots)
        if c is None:raise ValueError("BINARY_PERMUTATION_OUTSIDE_HULL")
        return [(c>>i)&1 for i in range(self.bits)]+[1]

    def decode(self,state):
        if (len(state)!=self.bits+1 or any(type(x) is not int or x not in (0,1) for x in state)
                or state[-1]!=1):raise ValueError("BINARY_PERMUTATION_KEY")
        mask=sum(x<<i for i,x in enumerate(state[:-1]))
        value=self.origin^_xor_columns(mask,self.basis)
        return _decode_symbols(value,self.symbols,self.original_width,self.planes)

    def project(self,state):return self.encode(state)
    def expand(self,state):return self.decode(state)

    def proof(self):
        out=dict(schema=1,kind="permutation-rooted-binary-span-v1",
            original_graph_sha256=self.source_digest,native_graph_sha256=self.graph.digest(),
            original_state_elements=self.original_width,native_state_elements=self.graph.state_elements,
            symbols=list(self.symbols),planes=self.planes,origin=format(self.origin,"x"),
            basis=[format(v,"x") for v in self.basis],biases=[format(v,"x") for v in self.biases],
            columns=[[format(v,"x") for v in row] for row in self.columns],
            generation_witnesses=[list(w) for w in self.witnesses],
            hull_states=self.hull_size if self.hull_size<1<<64 else None,
            reachable_lower_bound=self.lower_bound,translation_rank=self.translation_rank)
        if self.full_orbit:out["reachable_states"]=self.hull_size
        return out



def _translation_rank(columns,biases,r,check):
    # Finite permutation labels have positive-word inverses. The
    # normal translation subgroup contains the invariant span of all
    # actual pure translation biases under the reduced linear maps.
    identity=tuple(1<<j for j in range(r));rows={};queue=[]
    def insert(v):
        while v:
            check();p=v.bit_length()-1
            if p not in rows:rows[p]=v;queue.append(v);return
            v^=rows[p]
    for cols,b in zip(columns,biases):
        check()
        if cols==identity:insert(b)
    for v in queue:
        for cols in columns:
            check();insert(_xor_columns(v,cols))
            if len(rows)==r:return r
    return len(rows)

def _construct(graph,symbols,planes,origin,basis,biases,columns,witnesses,check,storage,*,inverse_maps=None):
    n=graph.state_elements;r=len(basis);width=n*planes;g=graph.generator_count
    if (graph.action_kind!="permutation" or not 0<r or r+1>=n
            or symbols!=tuple(sorted(set(graph.start))) or planes!=(len(symbols)-1).bit_length()
            or not 0<=origin<1<<width or len(biases)!=g or len(columns)!=g or len(witnesses)!=r
            or any(not 0<v<1<<width for v in basis)
            or len({v.bit_length()-1 for v in basis})!=r
            or any(not 0<=v<1<<r for v in biases)
            or any(len(row)!=r or any(not 0<=v<1<<r for v in row) for row in columns)):
        return None
    if _symbol_pack(graph.start,{x:i for i,x in enumerate(symbols)},planes,check)!=origin:return None
    # Basis generation witnesses are checked in insertion order. Their
    # encoded image uses the new vector with coefficient one and no
    # future vector. Every source basis vector must already be generated.
    for j,w in enumerate(witnesses):
        check()
        if len(w)!=2:return None
        label,source=w
        if type(label) is not int or type(source) is not int or not 0<=label<g or not -1<=source<j:
            return None
        mask=biases[label] if source==-1 else columns[label][source]
        if mask.bit_length()!=j+1:return None
    if inverse_maps is None:
        storage.fits(n*g*(storage.pointer+getsizeof(n)))
        inverse_maps=tuple(_inverse(move,check) for move in graph._data["action"]["generators"])
    # Independent source-action check, packed bit images against the
    # acquired label coefficients. No ambient dense matrix is produced.
    for i,inv in enumerate(inverse_maps):
        check()
        if _apply_bits(origin,inv,n,planes,check)^origin!=_xor_columns(biases[i],basis):return None
        for v,mask in zip(basis,columns[i]):
            check()
            if _apply_bits(v,inv,n,planes,check)!=_xor_columns(mask,basis):return None
    storage.fits(g*(r+1)**2*(2*storage.pointer+getsizeof(1)))
    matrices=[]
    for b,cols in zip(biases,columns):
        check();flat=[]
        for i in range(r):
            flat.extend((v>>i)&1 for v in cols);flat.append((b>>i)&1)
        flat.extend([0]*r+[1]);matrices.append((flat,2))
    bound=1<<r
    old=graph._data["expected_max_unique_states"]
    if old is not None:bound=min(bound,old)
    native=GraphDefinition.matrix(r+1,1,matrices,[0]*r+[1],generator_names=graph.generator_names,
                                 expected_max_unique_states=bound if bound<1<<64 else None)
    rank=_translation_rank(columns,biases,r,check)
    plan=PermutationBinaryHull(graph.digest(),native,symbols,n,planes,origin,basis,biases,columns,witnesses,rank)
    if plan.decode(native.start)!=graph.start:return None
    return plan


@optional_proof
def compile_permutation_binary_hull(graph,deadline=None,*,check=None):
    if graph.action_kind!="permutation":return None
    def tick():
        if check is not None:check()
        if deadline is not None and monotonic()>=deadline:raise ProofUnavailable("BINARY_PERMUTATION_DEADLINE")
    # Preserve the caller's measured proof lease attributes, if present.
    if check is not None:
        for name in ("remaining_seconds","continuation"):
            value=getattr(check,name,None)
            if value is not None:setattr(tick,name,value)
    n=graph.state_elements;symbols=tuple(sorted(set(graph.start)));planes=(len(symbols)-1).bit_length()
    if not planes or n<3:return None
    storage=ProofStorage(tick);g=graph.generator_count
    storage.fits(n*g*(storage.pointer+getsizeof(n)))
    inv=tuple(_inverse(move,tick) for move in graph._data["action"]["generators"])
    origin=_symbol_pack(graph.start,{x:i for i,x in enumerate(symbols)},planes,tick)
    basis=[];pivots={};witnesses=[];biases=[];columns=[[] for _ in inv]
    def insert(value,label,source):
        mask=0
        while value:
            tick();pivot=value.bit_length()-1;j=pivots.get(pivot)
            if j is None:
                j=len(basis)
                # This offer lowers to the existing matrix graph ABI
                # only when its worker element width strictly shrinks.
                # Wider bit-packed representations are not ruled out.
                if j+2>=n:raise ProofUnavailable("BINARY_PERMUTATION_NO_WIDTH_GAIN")
                storage.fits(g*(j+2)**2*storage.pointer)
                storage.retain(getsizeof(value)+getsizeof((label,source))+4*storage.pointer)
                pivots[pivot]=j;basis.append(value);witnesses.append((label,source))
                return mask^(1<<j)
            mask^=1<<j;value^=basis[j]
        return mask
    for label,move in enumerate(inv):
        tick();b=_apply_bits(origin,move,n,planes,tick)^origin
        biases.append(insert(b,label,-1))
    i=0;progress=ProofProgress(tick)
    while i<len(basis):
        tick();v=basis[i]
        for label,move in enumerate(inv):
            tick();c=insert(_apply_bits(v,move,n,planes,tick),label,i)
            storage.retain(getsizeof(c)+storage.pointer);columns[label].append(c)
        i+=1;progress.advance(g,(len(basis)-i)*g)
    return _construct(graph,symbols,planes,origin,tuple(basis),tuple(biases),
                      tuple(tuple(row) for row in columns),tuple(witnesses),tick,storage,inverse_maps=inv)


def restore_permutation_binary_hull(graph,supplied,*,deadline=None):
    if (not isinstance(supplied,dict) or supplied.get("kind")!="permutation-rooted-binary-span-v1"
            or supplied.get("original_graph_sha256")!=graph.digest()):return None
    try:
        def check():
            if deadline is not None and monotonic()>=deadline:raise ProofUnavailable("BINARY_PERMUTATION_DEADLINE")
        storage=ProofStorage(check)
        plan=_construct(graph,tuple(supplied["symbols"]),supplied["planes"],int(supplied["origin"],16),
            tuple(int(v,16) for v in supplied["basis"]),tuple(int(v,16) for v in supplied["biases"]),
            tuple(tuple(int(v,16) for v in row) for row in supplied["columns"]),
            tuple(tuple(w) for w in supplied["generation_witnesses"]),storage.check,storage)
        return plan if plan is not None and plan.proof()==supplied else None
    except (ProofUnavailable,MemoryError,TypeError,ValueError,KeyError,OverflowError):return None


@dataclass(frozen=True)
class BinaryPermutationHullLayers:
    chart:PermutationBinaryHull
    plan:object
    compact_backend:str
    backend="analytic_binary_permutation_hull"

    @property
    def domain(self):return self.plan.domain
    @property
    def start(self):return tuple(self.chart.decode(self.chart.graph.start))
    def layer_sizes(self):return self.plan.layer_sizes()
    def iter_layer_states(self,depth):
        for row in self.plan.iter_layer_states(depth):yield tuple(self.chart.decode(row))
