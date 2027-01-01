"""Exact colored bipartite canonization of a root and physical matrix state.

The allowed row group is a product of permutations on specified blocks.
Columns may be permuted independently, with preservation of the root
enforced by pairing its entries with the entries of the current state.
"""
from collections import Counter
from math import factorial, prod
from .structural_storage import ProofStorage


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
    storage.fits((rows*columns*2+rows+columns)*storage.pointer)
    edge=tuple(tuple((root[i*columns+j],state[i*columns+j])
                     for j in range(columns)) for i in range(rows))
    initial=tuple(tuple(block) for block in blocks)+(tuple(range(rows,rows+columns)),)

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
