"""Exact colored bipartite canonization of a root and physical matrix state.

The allowed row group is a product of permutations on specified blocks.
Columns may be permuted independently, with preservation of the root
enforced by pairing its entries with the entries of the current state.
"""
from collections import Counter
from dataclasses import dataclass
from sys import getsizeof
from math import factorial, prod
from .structural_storage import ProofStorage, ProofUnavailable


def canonical_root_matrix(root, state, rows, columns, blocks, check=None):
    """Return a canonical combined colored graph and its automorphism order.

    Individualization/refinement is exact, not promised polynomial.
    The signature suffices for orbit equality; it need not itself be
    a state in the original physical root coordinates.
    """
    tick=check if check is not None else lambda: None
    if len(root)!=rows*columns or len(state)!=len(root):
        raise ValueError("ROOT_MATRIX_CANONICAL_SHAPE")
    if sorted(i for block in blocks for i in block)!=list(range(rows)):
        raise ValueError("ROOT_MATRIX_CANONICAL_BLOCKS")
    storage=ProofStorage(check)
    storage.fits(storage.tuple_bytes(rows) + rows*storage.tuple_bytes(columns)
                 + rows*columns*storage.tuple_bytes(2))
    edge=tuple(tuple((root[i*columns+j],state[i*columns+j])
                     for j in range(columns)) for i in range(rows))
    initial=tuple(tuple(block) for block in blocks)+(tuple(range(rows,rows+columns)),)
    storage.retain(getsizeof(edge) + sum(getsizeof(row) + sum(map(getsizeof,row)) for row in edge))

    def labels(v,cell):
        if v<rows:
            if cell[0]<rows:return ()
            return tuple(sorted(Counter(edge[v][u-rows] for u in cell).items()))
        if cell[0]>=rows:return ()
        return tuple(sorted(Counter(edge[u][v-rows] for u in cell).items()))

    def exact_twins(cell):
        if cell[0]<rows:
            return all(edge[v]==edge[cell[0]] for v in cell[1:])
        j=cell[0]-rows
        return all(all(edge[i][v-rows]==edge[i][j] for i in range(rows))
                   for v in cell[1:])

    def refine(partition):
        while True:
            tick()
            result=[]
            for cell in partition:
                if len(cell)==1:
                    result.append(cell);continue
                groups={}
                for v in cell:
                    tick()
                    key=tuple(labels(v,other) for other in partition)
                    groups.setdefault(key,[]).append(v)
                result.extend(tuple(groups[key]) for key in sorted(groups))
            updated=tuple(result)
            if updated==partition:
                return updated
            partition=updated

    def children(partition, i, multiplier):
        cell=partition[i]
        for v in cell:
            yield partition[:i]+((v,),tuple(u for u in cell if u!=v))+partition[i+1:],multiplier

    stack=[iter(((initial,1),))]
    best=None
    count=0
    while stack:
        tick()
        entry=next(stack[-1],None)
        if entry is None:
            stack.pop();continue
        partition,multiplier=entry
        partition=refine(partition)
        # Genuine identical vertices may be split arbitrarily; every
        # ordering yields the same colored graph and contributes factorial.
        reduced=[]
        for cell in partition:
            if len(cell)>1 and exact_twins(cell):
                multiplier*=factorial(len(cell))
                reduced.extend((v,) for v in cell)
            else:
                reduced.append(cell)
        partition=tuple(reduced)
        ambiguous=[(len(cell),i) for i,cell in enumerate(partition) if len(cell)>1]
        if ambiguous:
            _,i=min(ambiguous)
            stack.append(children(partition,i,multiplier))
            continue
        r=tuple(cell[0] for cell in partition if cell[0]<rows)
        c=tuple(cell[0]-rows for cell in partition if cell[0]>=rows)
        signature=tuple(edge[i][j] for i in r for j in c)
        if best is None or signature<best:
            best,count=signature,multiplier
        elif signature==best:
            count+=multiplier
    return best,count


def root_compatible_matrix_blocks(root, n, m, moves, check):
    """Certify product row normalizers with induced root column permutations."""
    from .operator_stabilizer import AnchorMaps

    tick=check if check is not None else lambda:None
    columns={}
    for j in range(m):
        vector=tuple(root[i*m+j] for i in range(n))
        columns.setdefault(vector,[]).append(j)
    verifier=AnchorMaps(moves,n,"matrix",tick,capture=False)
    candidates={}
    for i in range(n):
        # A root-compatible row transposition preserves the row multiset.
        candidates.setdefault(tuple(sorted(root[i*m:(i+1)*m])),[]).append(i)
    generators=[]
    blocks=[]

    def column_swap(i,j):
        p=list(range(n))
        p[i],p[j]=j,i
        q=[None]*m
        for vector, indices in columns.items():
            target=columns.get(tuple(vector[k] for k in p))
            if target is None or len(target)!=len(indices):
                return None
            for a,b in zip(indices,target):
                q[a]=b
        return tuple(p),tuple(q)

    for group in candidates.values():
        local=[]
        for i in group:
            for part in local:
                tick()
                swap=column_swap(part[0],i)
                if swap is not None and verifier.verify(part[0],i):
                    part.append(i)
                    generators.append(swap)
                    break
            else:
                local.append([i])
        blocks.extend(local)
    return tuple(tuple(block) for block in blocks),tuple(generators),prod(
        factorial(len(indices)) for indices in columns.values())


def matrix_conjugate_reference(graph, maximum, check=None):
    """Bounded exact counts reference; not yet admitted in the public selector."""
    from math import prod
    from .graph_definition import GraphDefinition
    from .structural_storage import LocalTable, ProofUnavailable

    tick=check if check is not None else lambda:None
    action=graph.action
    if action["kind"]!="matrix":
        return None
    n,m=action["rows"],action["cols"]
    root=tuple(graph.start)
    moves=tuple(dict.fromkeys((g["modulo"],tuple(g["matrix"])) for g in action["generators"]))
    blocks,generators,kernel=root_compatible_matrix_blocks(root,n,m,moves,tick)
    if not generators:return None
    order=kernel*prod(factorial(len(block)) for block in blocks)
    key,aut=canonical_root_matrix(root,root,n,m,blocks,tick)
    assert aut==order
    seen={key}; table=LocalTable(check)
    frontier=[(root,order//aut)]; sizes=[]
    while frontier:
        following=[]
        sizes.append(sum(count for _,count in frontier))
        for state,_ in frontier:
            tick()
            for mod,matrix in moves:
                tick()
                child=tuple(GraphDefinition._multiply(matrix,state,n,m,mod))
                key,aut=canonical_root_matrix(root,child,n,m,blocks,tick)
                if key in seen:continue
                if len(seen)>=maximum:
                    raise ProofUnavailable("MATRIX_CONJUGATE_REFERENCE_LIMIT")
                if order%aut:
                    raise RuntimeError("MATRIX_CONJUGATE_ORBIT_SIZE")
                table.add(key,child)
                seen.add(key);following.append((child,order//aut))
        table.advance(seen,len(frontier))
        frontier=following
    return tuple(sizes),len(seen),blocks


@dataclass(frozen=True)
class MatrixConjugateLayers:
    """Exact physical layer counts via root-compatible matrix conjugation.

    Only the count/sample contract is admitted here. Full archive output
    requires a separate memory-bounded unique lift implementation.
    """
    rows: int
    columns: int
    blocks: tuple
    generators: tuple
    group_order: int
    layers: tuple
    sizes: tuple
    operator_applications: int
    witness_stats: tuple = ()
    witness_overhead: float = 0.0
    witness_estimated_saved: float = 0.0

    backend = "analytic_root_matrix_conjugation"

    @property
    def domain(self):
        return sum(self.sizes)

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        from collections import deque
        if not 0 <= depth < len(self.layers):
            return
        n,m = self.rows,self.columns
        for representative,count in self.layers[depth]:
            # The root duplicate-column kernel acts trivially on every
            # reachable state. The certified anchor swaps generate H.
            # Yield upon discovery, not after the entire orbit is generated.
            yield representative
            if count == 1:
                continue
            visited = {representative}
            queue = deque([representative])
            while queue:
                state = queue.popleft()
                for p,q in self.generators:
                    child = tuple(state[p[i]*m+q[j]] for i in range(n) for j in range(m))
                    if child in visited:
                        continue
                    visited.add(child)
                    yield child
                    if len(visited) == count:
                        break
                    queue.append(child)
                if len(visited) == count:
                    break
            if len(visited) != count:
                raise RuntimeError("MATRIX_CONJUGATE_LIFT_SIZE")

    @classmethod
    def compile(cls, graph, check, *, sample_limit, witness_cache=True):
        from sys import maxsize
        from .graph_definition import GraphDefinition
        from .row_multiset_quotient import _bounded_power
        from .structural_storage import LocalTable, ProofStorageExceeded
        from .physical_witness_cache import PhysicalWitnessCache
        from time import perf_counter
        tick = check if check is not None else lambda:None
        action = graph._data["action"]
        if action["kind"] != "matrix":
            return None
        n,m = action["rows"],action["cols"]
        root = tuple(graph.start)
        # All equal root columns remain equal under left actions. They
        # contribute a kernel to the group but no extra physical states.
        distinct_columns = len({tuple(root[i*m+j] for i in range(n)) for j in range(m)})
        if distinct_columns <= 1:
            # With one distinct column this quotient is the existing
            # root-fixed row multiset, not an independent additional plan.
            return None
        moves = tuple(dict.fromkeys((g["modulo"],tuple(g["matrix"])) for g in action["generators"]))
        blocks,generators,kernel = root_compatible_matrix_blocks(root,n,m,moves,tick)
        if not generators:
            return None
        if all(tuple(root[i*m:(i+1)*m]) == tuple(root[p[i]*m:(p[i]+1)*m])
               for p,_ in generators for i in range(n)):
            # Root row multiset already covers all these generators.
            return None
        order = kernel * prod(factorial(len(block)) for block in blocks)
        table = LocalTable(check)
        storage = table.storage
        # At minimum one signature outer tuple, its distinct edge pair
        # objects, one physical tuple, and one record per retained orbit.
        # The upper estimate of physical states (not divided by group
        # order) is safe even for arbitrary non-free actions.
        unit = 2*storage.tuple_bytes(n*m) + n*m*storage.tuple_bytes(2) + storage.tuple_bytes(2)
        bound = maxsize//unit
        if storage.remaining is not None:
            bound = min(bound,storage.remaining//unit)
        if bound < 1:
            raise ProofUnavailable("MATRIX_CONJUGATE_STORAGE")
        alphabet = (1<<64) if any(mod==0 for mod,_ in moves) else max(mod for mod,_ in moves)
        upper = _bounded_power(alphabet,n*distinct_columns,bound)
        if alphabet != 1<<64 and any(v<0 or v>=alphabet for v in root):
            upper += 1
        # Unknown/oversize domain demands an external time lease or a
        # measured competing continuation. No assumed orbit compression.
        if upper > bound and getattr(check,"remaining_seconds",None) is None and getattr(check,"continuation",None) is None:
            raise ProofUnavailable("MATRIX_CONJUGATE_UNBOUNDED_PROPOSAL")
        key,aut = canonical_root_matrix(root,root,n,m,blocks,tick)
        if aut != order:
            raise RuntimeError("MATRIX_CONJUGATE_ROOT_ORBIT")
        first = (root,1)
        table.add(key,*key,root,first)
        seen = {key}
        frontier = [first]
        layers,sizes = [],[]
        applications = 0
        witness=PhysicalWitnessCache(storage,enabled=witness_cache)
        while frontier:
            witness.start_layer()
            layer = tuple(frontier)
            layers.append(layer)
            sizes.append(sum(count for _,count in layer))
            following=[]
            for state,_ in frontier:
                tick()
                for mod,matrix in moves:
                    tick()
                    child=tuple(GraphDefinition._multiply(matrix,state,n,m,mod))
                    applications += 1
                    if witness.seen(child):
                        continue
                    start_canon=perf_counter()
                    try:
                        key,aut=canonical_root_matrix(root,child,n,m,blocks,tick)
                    except (ProofStorageExceeded, MemoryError):
                        if not witness.known:
                            raise
                        witness.release()
                        key,aut=canonical_root_matrix(root,child,n,m,blocks,tick)
                    canon_seconds=perf_counter()-start_canon
                    if key in seen:
                        witness.record(child,canon_seconds)
                        continue
                    if order%aut:
                        raise RuntimeError("MATRIX_CONJUGATE_ORBIT_SIZE")
                    record = child,order//aut
                    try:
                        table.add(key,*key,child,*child,record)
                    except ProofStorageExceeded:
                        witness.release()
                        table.add(key,*key,child,*child,record)
                    seen.add(key)
                    following.append(record)
                    witness.record(child,canon_seconds)
                witness.finish_row()
                table.advance(seen,1)
            frontier=following
        # The public sampler stops at sample_limit per layer; the iterator
        # never discovers more states than consumed, plus one temporary.
        # Charge seen/queue and two output layers conservatively. Reading
        # counts doesn't require holding the canonical keys afterwards.
        del seen
        witness.finish()
        storage.refresh()
        sample_count = min(sample_limit,max(sizes))
        row_bytes = storage.tuple_bytes(n*m) + n*m*getsizeof(0)
        # A Python state may use larger signed64 integer objects than zero.
        row_bytes += n*m*(getsizeof(1<<63)-getsizeof(0))
        from collections import deque
        # Actual container sizes for this bounded output contract (list
        # append over-allocation is included by constructing it the same way).
        sample_rows = []
        for _ in range(sample_count):
            sample_rows.append(None)
        container_bytes = (getsizeof(set(range(sample_count))) +
                           getsizeof(deque(range(sample_count))) +
                           2*getsizeof(sample_rows))
        sample_bytes = sample_count*(3*row_bytes + 2*getsizeof([None]*(n*m))) + container_bytes
        storage.fits(sample_bytes)
        return cls(n,m,blocks,generators,order//kernel,tuple(layers),tuple(sizes),applications,
                   tuple(witness.stats.items()),witness.overhead,witness.saved)
