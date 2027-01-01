"""Normal transposition subgroup and its compact block quotient.

For the group G of root-compatible coordinate normalizers, the
transpositions fixing the root without relabeling generate a normal
subgroup K. Its coordinate orbits are the maximal certified swap
blocks. G/K acts by permutations of these blocks, so order-preserving
maps of equally-sized blocks represent cosets without enumerating K.
"""
from dataclasses import dataclass,field
from sys import maxsize,getsizeof
from .structural_storage import ProofStorage,ProofUnavailable
from .operator_normalizer_search import CoordinateNormalizerSearch
from .explicit_matrix_normalizer import select_position_group


@dataclass(frozen=True)
class BlockCosets:
    blocks: tuple
    maps: tuple
    kind: str
    full: bool
    tested: int
    lift_memo: bool=True
    lift_receipt: dict=field(default_factory=dict,compare=False)
    label_maps: tuple | None=None
    block_permutations: tuple | None=None

    @property
    def order(self):
        return len(self.maps)

    def image(self,rows,mapping):
        p,q=mapping
        if self.kind=="matrix":
            if q is None:
                return tuple(rows[i] for i in p)
            return tuple(tuple(rows[i][j] for j in q) for i in p)
        if q is None:
            return tuple(rows[i] for i in p)
        return tuple((q[rows[i][0]],) for i in p)

    def canonical_images(self,base_rows,check=None):
        from .row_multiset_quotient import _canonical
        tick=check if check is not None else lambda:None
        # Rank-preserving maps between blocks preserve their existing row
        # sort order unless a column/symbol relabel changes that order.
        for mapping in self.maps:
            tick()
            image=self.image(base_rows,mapping)
            yield image if mapping[1] is None else _canonical(image,self.blocks)

    def canonical(self,base_rows,check=None):
        best=None
        repeats=0
        for image in self.canonical_images(base_rows,check):
            if best is None or image<best:
                best,repeats=image,1
            elif image==best:
                repeats+=1
        if not repeats or self.order%repeats:
            raise RuntimeError("BLOCK_COSET_STABILIZER")
        return best,self.order//repeats

    def ambient_upper(self,alphabet,limit,check=None):
        """Burnside upper bound for K-multiset tuples under block cosets.

        On a cycle of blocks, a fixed tuple is determined by the row
        multiset in any one block; compensating column/symbol action may
        further restrict it but cannot create additional choices.
        """
        from .row_multiset_quotient import _quotient_upper
        tick=check if check is not None else lambda:None
        cap=limit*self.order
        owner={i:k for k,block in enumerate(self.blocks) for i in block}
        ways={len(block):_quotient_upper(alphabet,(block,),cap,tick) for block in self.blocks}
        total=0
        for p,_ in self.maps:
            tick()
            mapping=tuple(owner[p[block[0]]] for block in self.blocks)
            visited=set()
            count=1
            for i in range(len(mapping)):
                if i in visited:
                    continue
                width=len(self.blocks[i])
                while i not in visited:
                    visited.add(i)
                    i=mapping[i]
                count*=ways[width]
                if count>cap:
                    return limit+1
            total+=count
            if total>cap:
                return limit+1
        return total//self.order

    def lifts(self,base_rows):
        from .row_multiset_quotient import _lifts
        # One K orbit per distinct coset image, with constant workspace
        # inside the row-multiset lift. If image-key memo admission fails,
        # a repeated earlier image is checked directly instead.
        visited=set() if self.lift_memo else None
        for k,image in enumerate(self.canonical_images(base_rows)):
            if visited is not None:
                if image in visited:
                    continue
                try:
                    visited.add(image)
                except MemoryError:
                    visited=None
                    self.lift_receipt["resource_deferred"]=self.lift_receipt.get("resource_deferred",0)+1
            if visited is None:
                from itertools import islice
                if any(image==previous for previous in islice(self.canonical_images(base_rows),k)):
                    continue
            yield from _lifts(image,self.blocks)



class BlockRelationSearch(CoordinateNormalizerSearch):
    """Search the quotient on actual blocks rather than forced row ranks.

    A directed edge value is the entire ordered interface between two
    blocks. The same projection refinement therefore checks every entry
    of every operator at a complete block assignment. Sparse
    permutation interfaces store only one outgoing rank per source row.
    """
    def __init__(self,root,blocks,moves,kind,check):
        self.parts=tuple(tuple(sorted(block)) for block in blocks)
        self.kind=kind
        self.physical_root=root
        self.physical_rows=len(root)
        self.edge_cache={}
        if kind=="matrix":
            columns=len(root[0])
            operators=moves
        else:
            self.symbols=tuple(dict.fromkeys(row[0] for row in root))
            self.symbol_index={x:i for i,x in enumerate(self.symbols)}
            self.part_rank={i:r for part in self.parts for r,i in enumerate(part)}
            self.part_owner={i:k for k,part in enumerate(self.parts) for i in part}
            columns=len(self.symbols)
            operators=tuple((None,move) for move in moves)
        super().__init__(root,len(blocks),columns,operators,check)

    def edges(self,i,j):
        key=i,j
        found=self.edge_cache.get(key)
        if found is not None:
            return found
        left,right=self.parts[i],self.parts[j]
        width=len(left)*len(right) if self.kind=="matrix" else len(left)
        self.storage.fits(len(self.moves)*self.storage.tuple_bytes(width))
        result=[]
        for _,move in self.moves:
            self.tick()
            if self.kind=="matrix":
                n=self.physical_rows
                value=tuple(move[a*n+b] for a in left for b in right)
            else:
                value=tuple(self.part_rank[move[a]] if self.part_owner[move[a]]==j else -1 for a in left)
            result.append(value)
        result=tuple(result)
        self.storage.retain(getsizeof(result)+sum(map(getsizeof,result)))
        self.edge_cache[key]=result
        return result

    def vertex_key(self,i):
        from collections import Counter
        part=self.parts[i]
        row=self.physical_root[part[0]]
        root_tag=tuple(sorted(row)) if self.kind=="matrix" else sum(r==row for r in self.physical_root)
        diag=self.edges(i,i)
        return len(part),root_tag,frozenset(Counter((mod,val) for (mod,_),val in zip(self.moves,diag)).items())

    def root_keys(self,colors,v):
        row=self.physical_root[self.parts[v][0]]
        if self.kind=="matrix":
            for j,color in enumerate(colors):
                yield color,row[j]
        else:
            symbol=self.symbol_index[row[0]]
            for j,color in enumerate(colors):
                yield color,int(symbol==j)

    def operator_keys(self,colors,prefix,v):
        diag=self.edges(v,v)
        out=tuple(self.edges(v,i) for i in prefix)
        inc=tuple(self.edges(i,v) for i in prefix)
        for k,color in enumerate(colors):
            self.tick()
            yield (color,diag[k])+tuple(e[k] for e in out)+tuple(e[k] for e in inc)

    def physical_permutation(self,p):
        result=[None]*self.physical_rows
        for i,j in enumerate(p):
            for a,b in zip(self.parts[i],self.parts[j]):
                result[a]=b
        return tuple(result)

def discover_block_cosets(root,blocks,moves,kind,check):
    tick=check if check is not None else lambda:None
    n=len(root)
    if len(blocks)<2 or all(len(block)==1 for block in blocks):
        return None
    from collections import Counter
    if kind=="matrix":
        tags=[(len(block),tuple(sorted(root[block[0]]))) for block in blocks]
    else:
        counts=Counter(root)
        tags=[(len(block),counts[root[block[0]]]) for block in blocks]
    if len(set(tags))==len(blocks):
        return None
    storage=ProofStorage(check)
    if kind=="matrix":
        m=len(root[0])
        search=BlockRelationSearch(root,blocks,moves,kind,check)
        def compensator(p):
            source={}
            for j in range(m):
                vector=tuple(root[p[i]][j] for i in range(n))
                source.setdefault(vector,[]).append(j)
            used={}
            q=[]
            for j in range(m):
                vector=tuple(root[i][j] for i in range(n))
                k=used.get(vector,0)
                q.append(source[vector][k])
                used[vector]=k+1
            return None if q==list(range(m)) else tuple(q)
        extra=storage.tuple_bytes(m)
    else:
        seed=tuple(row[0] for row in root)
        search=BlockRelationSearch(root,blocks,moves,kind,check)
        def compensator(p):
            q={seed[j]:seed[i] for i,j in enumerate(p)}
            return None if all(a==b for a,b in q.items()) else q
        extra=storage.tuple_bytes(len(set(seed)))+getsizeof(dict.fromkeys(set(seed)))
    if search.permutation_upper==1:
        return None
    capacity=maxsize//max(1,storage.tuple_bytes(n)+extra)
    storage.refresh()
    if storage.remaining is not None:
        capacity=min(capacity,storage.remaining//max(1,storage.tuple_bytes(n)+extra))
    positions,full,label_maps=select_position_group(search,storage,capacity,check,capture=True)
    if len(positions)<2:
        return None
    maps=[]
    for block_p in positions:
        tick()
        p=search.physical_permutation(block_p)
        q=compensator(p)
        storage.retain(getsizeof(p)+getsizeof(q)+storage.tuple_bytes(2))
        maps.append((p,q))
    storage.refresh()
    memo=True
    try:
        # Each coset key consists of the outer row tuple and rows that
        # may be re-encoded. Fall back to streaming earlier-image checks.
        storage.fits(len(maps)*(storage.tuple_bytes(n)+sum(storage.tuple_bytes(len(r)) for r in root)))
    except ProofUnavailable:
        memo=False
    result=BlockCosets(blocks,tuple(maps),kind,full,search.tested,memo,
                       label_maps=label_maps,block_permutations=positions)
    if any(result.image(root,mapping)!=root for mapping in maps):
        raise RuntimeError("BLOCK_COSET_ROOT")
    return result
