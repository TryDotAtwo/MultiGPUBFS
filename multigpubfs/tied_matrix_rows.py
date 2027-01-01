"""Exact coordinate synchronization for arbitrary mixed-modulus matrix actions.

Partition refinement uses every labeled row operator, not observed state
enumeration. Equal physical rows are merged, zero rows omitted, and equal
root columns shared. Signed wrapping remains part of each transition.
"""
from dataclasses import dataclass
from sys import getsizeof

from .graph_definition import GraphDefinition, wrap_i64, I64_MIN, I64_MAX
from .incoming_credit import _WORD
from .affine_coordinates import _Budget, AffineBudgetExceeded
from .structural_storage import ProofStorage, optional_proof
from .root_module_coordinates import _canonical


def _initial_partition(rows):
    ids={}
    return [ids.setdefault(row,len(ids)) for row in rows]


def _class_representatives(mapping,*,zero=False):
    """Require stable first-occurrence class numbering."""
    out=[]
    for i,j in enumerate(mapping):
        if type(j) is not int or j<(-1 if zero else 0):return None
        if zero and j==-1:continue
        if j>len(out):return None
        if j==len(out):out.append(i)
    return tuple(out)


def _row_signature(matrix,row,n,classes,zero,mod,maximum):
    """Exact equality type after aggregating tied inputs.

    Signed coefficient representatives are legitimate because the physical
    dot product wraps modulo 2**64. For non-power moduli, a proof that this
    *aggregated* dot never wraps is enough; the uncompressed dot may have
    enormous cancelling coefficients. Rows with the same word signature
    necessarily get the same safety type.
    """
    q=mod if mod and _WORD%mod==0 else _WORD
    sums={}
    if row<n:
        for j in range(n):
            a=matrix[row*n+j]
            block=classes[j]
            if a and block!=zero:
                sums[block]=(sums.get(block,0)+a)%q
    if mod and q==_WORD and maximum is not None:
        coefficients={i:wrap_i64(x) for i,x in sums.items()}
        lower=sum(min(0,x*(maximum-1)) for x in coefficients.values())
        upper=sum(max(0,x*(maximum-1)) for x in coefficients.values())
        if I64_MIN<=lower and upper<=I64_MAX:
            q=mod
            sums={i:x%q for i,x in coefficients.items()}
    return q,tuple(sorted((i,x) for i,x in sums.items() if x))


def _label_rules(graph,budget):
    """Post-action physical box and actual exceptional-root receipts."""
    action=graph._data["action"]
    n,c=action["rows"],action["cols"]
    generators=action["generators"]
    root=tuple(graph.start)
    canonical_outputs=all(g["modulo"] for g in generators)
    maximum=max(g["modulo"] for g in generators) if canonical_outputs else None
    canonical_root=maximum is not None and all(0<=v<maximum for v in root)
    for label,g in enumerate(generators):
        budget.charge(0)
        mod,a=g["modulo"],g["matrix"]
        exceptional=None
        # Only an odd/non-power label's stronger post-domain proof needs
        # this exceptional first-step check; the word and divisor rules
        # apply to arbitrary signed source values.
        if mod and _WORD%mod and maximum is not None and not canonical_root:
            child=graph.successor(list(root),label)
            exceptional=tuple(tuple(child[i*c:(i+1)*c]) for i in range(n))+((0,)*c,)
        yield a,mod,maximum,exceptional


def _compress_columns(graph):
    action=graph._data["action"]
    root=graph.start
    c=action["cols"]
    return tuple(_initial_partition(tuple(root[j::c]) for j in range(c)))


@dataclass(frozen=True)
class TiedMatrixGraph:
    source_digest: str
    graph: GraphDefinition
    row_map: tuple
    column_map: tuple
    row_reps: tuple
    column_reps: tuple
    bound: int

    @property
    def hull_size(self):return self.bound

    def decode(self,state):
        n,c=len(self.row_reps),len(self.column_reps)
        if not _canonical(state,0,n*c):raise ValueError("TIED_MATRIX_NATIVE_DOMAIN")
        return [state[i*c+j] if i>=0 else 0 for i in self.row_map for j in self.column_map]

    def encode(self,state):
        n,c=len(self.row_map),len(self.column_map)
        if not _canonical(state,0,n*c):raise ValueError("TIED_MATRIX_PHYSICAL_DOMAIN")
        reduced=[state[i*c+j] for i in self.row_reps for j in self.column_reps]
        if self.decode(reduced)!=list(state):raise ValueError("TIED_MATRIX_PHYSICAL_DOMAIN")
        return reduced

    def proof(self):
        return dict(schema=1,kind="matrix-tied-rows-v1",original_graph_sha256=self.source_digest,
                    native_graph_sha256=self.graph.digest(),
                    original_state_elements=len(self.row_map)*len(self.column_map),
                    native_state_elements=self.graph.state_elements,
                    hull_states=self.bound if self.bound<_WORD else None,
                    row_map=list(self.row_map),column_map=list(self.column_map))


def _certify(graph,row_map,column_map,budget):
    if graph.action_kind!="matrix":return None
    action=graph._data["action"]
    n,c=action["rows"],action["cols"]
    if len(row_map)!=n or len(column_map)!=c:return None
    row_reps=_class_representatives(row_map,zero=True)
    col_reps=_class_representatives(column_map)
    if row_reps is None or col_reps is None:return None
    r,k=len(row_reps),len(col_reps)
    if not 0<r<=n or not 0<k<=c or r*k>=n*c:return None
    root=graph.start
    compact=[root[i*c+j] for i in row_reps for j in col_reps]
    # Left inverse and root: every omitted coordinate is genuinely tied.
    if [compact[i*k+j] if i>=0 else 0 for i in row_map for j in column_map]!=root:return None
    moves=[]
    storage=ProofStorage(lambda:budget.charge(0))
    storage.fits((len(action["generators"])*r*r+2*r*r+n*c)
                 *(storage.pointer+getsizeof(_WORD)))
    for a,mod,maximum,exceptional in _label_rules(graph,budget):
        # Direct proof independent of the partition-refinement search.
        representatives=tuple(_row_signature(a,i,n,row_map,-1,mod,maximum) for i in row_reps)
        zero_signature=_row_signature(a,n,n,row_map,-1,mod,maximum)
        for i,block in enumerate(row_map):
            budget.charge(0)
            if _row_signature(a,i,n,row_map,-1,mod,maximum)!=(representatives[block] if block>=0 else zero_signature):
                return None
            if exceptional is not None:
                expected=exceptional[row_reps[block]] if block>=0 else (0,)*c
                if exceptional[i]!=expected:return None
        # Preserve the physical operation for the representative exactly:
        # aggregate over equal source rows *in the word ring*. Even when a
        # stronger odd-residue equality was proved on the canonical box,
        # never change the wrap behavior of an exceptional root.
        matrix=[]
        for i in row_reps:
            budget.charge(0)
            values=[0]*r
            for j,value in enumerate(a[i*n:(i+1)*n]):
                if row_map[j]>=0:values[row_map[j]]+=value
            matrix.extend(map(wrap_i64,values))
        moves.append((matrix,mod))
    if any(mod==0 for _,mod in moves):
        bound=_WORD**(r*k)
    else:
        maximum=max(mod for _,mod in moves)
        bound=maximum**(r*k)+int(any(x<0 or x>=maximum for x in compact))
    cap=graph._data["expected_max_unique_states"]
    expected=bound if cap is None else min(bound,cap)
    native=GraphDefinition.matrix(r,k,moves,compact,generator_names=graph.generator_names,
                                  expected_max_unique_states=expected if expected<_WORD else None)
    return TiedMatrixGraph(graph.digest(),native,tuple(row_map),tuple(column_map),row_reps,col_reps,bound)


@optional_proof
def compile_tied_matrix_graph(graph,*,deadline=None,check=None,maximum_elements=None,maximum_terms=None):
    """Coarsest stable equality partition for the certified label rules.

    Every split strictly refines the partition, so at most n+1 blocks
    can occur. No graph family, state count, or heuristic cutoff is used.
    """
    if graph.action_kind!="matrix":return None
    budget=_Budget(None,deadline,check);tick=lambda:budget.charge(0)
    try:
        tick()
        action=graph._data["action"]
        n,c=action["rows"],action["cols"]
        if n<2:return None
        root=graph.start
        classes=_initial_partition([tuple(root[i*c:(i+1)*c]) for i in range(n)]+[(0,)*c])
        # No equality with another row or zero can ever be introduced by
        # refinement. Equal columns alone are covered by the existing chart.
        if len(set(classes))==n+1:return None
        column_map=_compress_columns(graph)
        k=len(set(column_map))
        def possible(blocks):
            # Root-distinct columns and nonzero row blocks cannot merge
            # later. Each refinement can only increase these exact floors.
            rows=blocks-1
            return (rows<n and (maximum_elements is None or rows*k<=maximum_elements)
                    and (maximum_terms is None or rows*rows*k<=maximum_terms))
        if not possible(len(set(classes))):return None
        rules_storage=ProofStorage(tick)
        rules=[]
        for rule in _label_rules(graph,budget):
            exc=rule[3]
            if exc is not None:
                rules_storage.retain(getsizeof(exc)+sum(getsizeof(row)+sum(getsizeof(v) for v in row) for row in exc))
            rules.append(rule)
        while True:
            tick();changed=False
            for a,mod,maximum,exceptional in rules:
                groups={};refined=[];zero=classes[n]
                storage=ProofStorage(tick)
                for i in range(n+1):
                    tick()
                    key=(classes[i],_row_signature(a,i,n,classes,zero,mod,maximum),
                         None if exceptional is None else exceptional[i])
                    found=groups.get(key)
                    if found is None:
                        # Exact memory charge for newly retained signature
                        # payload, including the actual sparse coefficients.
                        signature=key[1][1]
                        storage.retain(getsizeof(key)+getsizeof(key[1])+getsizeof(signature)+
                            sum(getsizeof(pair)+sum(getsizeof(v) for v in pair) for pair in signature))
                        found=len(groups);groups[key]=found
                    refined.append(found)
                if refined!=classes:
                    classes=refined;changed=True
                    if not possible(len(groups)):return None
            if not changed:break
        zero=classes[n];ids={}
        mapping=tuple(-1 if block==zero else ids.setdefault(block,len(ids)) for block in classes[:n])
        if not 0<len(ids)<n:return None
        return _certify(graph,mapping,column_map,budget)
    except AffineBudgetExceeded:
        return None


def restore_tied_matrix_graph(graph,supplied):
    if not isinstance(supplied,dict) or supplied.get("kind")!="matrix-tied-rows-v1":return None
    if any(not isinstance(supplied.get(k),list) for k in ("row_map","column_map")):return None
    plan=_certify(graph,tuple(supplied["row_map"]),tuple(supplied["column_map"]),_Budget(None,None,None))
    return plan if plan is not None and plan.proof()==supplied else None
