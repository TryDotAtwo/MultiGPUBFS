"""The least rooted displacement subspace for arbitrary binary matrix actions.

The physical left multiplication acts on every column. Pack complete
rows as bit blocks and apply coefficient parity without materializing a
flattened ambient action matrix.
"""
from dataclasses import dataclass
from sys import getsizeof

from .binary_affine_normal_nearest import _inverse
from .permutation_binary_hull import _translation_rank
from .structural_storage import ProofStorage,ProofProgress,optional_proof


def _pack(state):
    bits=bytearray((len(state)+7)//8)
    for i,x in enumerate(state):
        if x:bits[i//8]|=1<<(i%8)
    return int.from_bytes(bits,"little")


def _apply_rows(rows,vector,width,mask,check):
    out=0
    for i,row in enumerate(rows):
        check();value=0
        for j in row:value^=(vector>>(j*width))&mask
        out|=value<<(i*width)
    return out


def _linear_combination(mask,basis):
    result=0
    while mask:
        bit=mask&-mask;result^=basis[bit.bit_length()-1];mask^=bit
    return result


@dataclass(frozen=True)
class BinaryMatrixHull:
    source_digest:str
    width:int
    origin:int
    basis:tuple
    pivots:dict
    columns:tuple
    biases:tuple
    translation_rank:int

    @property
    def bits(self):return len(self.basis)

    @property
    def hull_size(self):return 1<<self.bits

    @property
    def lower_bound(self):return max(self.bits+1,1<<self.translation_rank)

    def encode(self,state):
        if len(state)!=self.width or any(type(v) is not int or v not in (0,1) for v in state):
            raise ValueError("BINARY_MATRIX_HULL_PHYSICAL")
        value=_pack(state)^self.origin;mask=0
        while value:
            j=self.pivots.get(value.bit_length()-1)
            if j is None:raise ValueError("BINARY_MATRIX_HULL_OUTSIDE")
            value^=self.basis[j];mask^=1<<j
        return [(mask>>j)&1 for j in range(self.bits)]+[1]

    def decode(self,state):
        if len(state)!=self.bits+1 or state[-1]!=1 or any(type(x) is not int or x not in (0,1) for x in state):
            raise ValueError("BINARY_MATRIX_HULL_KEY")
        value=self.origin^_linear_combination(_pack(state[:-1]),self.basis)
        packed=value.to_bytes((self.width+7)//8,"little")
        return [(packed[i//8]>>(i%8))&1 for i in range(self.width)]

    def evidence(self):
        return dict(source_graph_sha256=self.source_digest,physical_elements=self.width,
                    rank=self.bits,translation_rank=self.translation_rank,
                    reachable_lower_bound=self.lower_bound,hull_states=self.hull_size)


@optional_proof
def compile_binary_matrix_hull(graph,check):
    if graph.action_kind!="matrix":return None
    action=graph._data["action"]
    if any(g["modulo"]!=2 for g in action["generators"]) or any(x not in (0,1) for x in graph.start):
        return None
    storage=ProofStorage(check);check=storage.check
    rows,cols=action["rows"],action["cols"];width=rows*cols;g=graph.generator_count
    storage.fits(g*storage.pointer)
    programs=[]
    for label in action["generators"]:
        check();matrix=label["matrix"]
        program=[]
        for i in range(rows):
            check();storage.fits(rows*(storage.pointer+getsizeof(0)))
            row=tuple(j for j in range(rows) if matrix[i*rows+j]&1)
            storage.retain(getsizeof(row)+len(row)*getsizeof(0)+2*storage.pointer);program.append(row)
        program=tuple(program)
        programs.append(program)
    block=(1<<cols)-1;origin=_pack(graph.start)
    def apply(label,x):return _apply_rows(programs[label],x,cols,block,check)
    basis=[];pivots={};biases=[];columns=[[] for _ in programs]
    def insert(value):
        mask=0
        while value:
            check();p=value.bit_length()-1;j=pivots.get(p)
            if j is None:
                j=len(basis)
                storage.retain(getsizeof(value)+getsizeof(p)+getsizeof(j)+5*storage.pointer)
                storage.fits(g*(j+1)*(getsizeof(value)+storage.pointer))
                pivots[p]=j;basis.append(value)
                return mask^(1<<j)
            mask^=1<<j;value^=basis[j]
        return mask
    for label in range(g):biases.append(insert(apply(label,origin)^origin))
    if not basis:return None
    # A genuine nonzero translation fixes every initial displacement,
    # since these vectors lie in the least invariant hull. If none can
    # possibly do so, do not acquire an irrelevant full chart. If all
    # actions fix the initial basis, it is already invariant and the
    # ordinary pure XOR path handles the whole problem.
    potential_pure=False;potential_shared=False
    for label in range(g):
        check();fixes=all(apply(label,v)==v for v in basis)
        potential_pure=potential_pure or bool(biases[label]) and fixes
        potential_shared=potential_shared or not fixes
    if not potential_pure or not potential_shared:return None
    progress=ProofProgress(check);k=0
    while k<len(basis):
        v=basis[k]
        for label in range(g):
            check();c=insert(apply(label,v));columns[label].append(c)
            storage.retain(getsizeof(c)+storage.pointer)
        k+=1;progress.advance(g,(len(basis)-k)*g)
    if not basis:return None
    basis=tuple(basis);biases=tuple(biases);columns=tuple(tuple(c) for c in columns)
    identity=tuple(1<<j for j in range(len(basis)))
    # Verify the exact original affine relations and the required
    # invertibility of the restriction, not of the ambient matrix.
    pure=shared=False
    for label,(bs,cs) in enumerate(zip(biases,columns)):
        check()
        if apply(label,origin)^origin!=_linear_combination(bs,basis):raise RuntimeError("BINARY_MATRIX_HULL_BIAS")
        for v,mask in zip(basis,cs):
            if apply(label,v)!=_linear_combination(mask,basis):raise RuntimeError("BINARY_MATRIX_HULL_INTERTWINER")
        if cs==identity:pure=pure or bool(bs)
        else:
            shared=True
            if _inverse(cs,check) is None:return None
    if not pure or not shared:return None
    translation_rank=_translation_rank(columns,biases,len(basis),check)
    return BinaryMatrixHull(graph.digest(),width,origin,basis,pivots,columns,biases,translation_rank)
