"""Exact layer quotient for finite root-compatible coordinate groups."""
from dataclasses import dataclass,field
from math import lcm
from sys import maxsize,getsizeof
from .structural_storage import ProofStorage, LocalTable, ProofUnavailable
from .operator_normalizer_search import MatrixNormalizerSearch
from .row_multiset_quotient import _bounded_power
from .graph_definition import GraphDefinition


def _permutation_order(p):
    seen=set()
    result=1
    for i in range(len(p)):
        if i in seen:
            continue
        k=0
        while i not in seen:
            seen.add(i)
            k+=1
            i=p[i]
        result=lcm(result,k)
    return result


def _powers(p):
    current=tuple(range(len(p)))
    for _ in range(_permutation_order(p)):
        yield current
        current=tuple(p[i] for i in current)


def _action_map(root,n,m,moves,index,p,tick):
    # p maps output rows to old row indexes. For each target root
    # column find an old column with identical projected vector. Equal
    # root columns use their fixed occurrence order, giving a section.
    source={}
    for j in range(m):
        vector=tuple(root[p[i]*m+j] for i in range(n))
        source.setdefault(vector,[]).append(j)
    q=[]
    used={}
    for j in range(m):
        vector=tuple(root[i*m+j] for i in range(n))
        k=used.get(vector,0)
        q.append(source[vector][k])
        used[vector]=k+1
    labels=[]
    for mod,a in moves:
        tick()
        labels.append(index[mod,tuple(a[p[i]*n+p[j]] for i in range(n) for j in range(n))])
    return (tuple(p[i]*m+q[j] for i in range(n) for j in range(m)),tuple(labels))


def _image(state, mapping):
    return tuple(state[i] for i in mapping)


@dataclass(frozen=True)
class ExplicitMatrixLayers:
    group: tuple
    layers: tuple
    sizes: tuple
    search_tested: int
    full_group: bool
    applications: int
    orbit_counts: tuple
    lift_memo: bool
    lift_receipt: dict=field(default_factory=dict,compare=False)
    backend = "analytic_explicit_matrix_normalizer"

    @property
    def domain(self):
        return sum(self.sizes)

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if not 0<=depth<len(self.layers):
            return
        for state,count in zip(self.layers[depth],self.orbit_counts[depth]):
            emitted=0
            visited=set() if self.lift_memo else None
            for k,(mapping,_) in enumerate(self.group):
                child=_image(state,mapping)
                if visited is not None:
                    if child in visited:
                        continue
                    try:
                        visited.add(child)
                    except MemoryError:
                        visited=None
                        self.lift_receipt["resource_deferred"]=self.lift_receipt.get("resource_deferred",0)+1
                if visited is None:
                    # Constant additional state storage. Compare exact
                    # vectors, no hash-only equality, no duplicate output.
                    if any(child==_image(state,self.group[i][0]) for i in range(k)):
                        continue
                yield child
                emitted+=1
                if emitted==count:
                    break
            if emitted!=count:
                raise RuntimeError("MATRIX_NORMALIZER_LIFT_COUNT")

    @classmethod
    def compile(cls,graph,check,*,archive=False,sample_limit=1000):
        tick=check if check is not None else lambda:None
        action=graph._data["action"]
        if action["kind"]!="matrix":
            return None
        n,m=action["rows"],action["cols"]
        root=tuple(graph.start)
        moves=tuple(dict.fromkeys((g["modulo"],tuple(g["matrix"])) for g in action["generators"]))
        if not moves or n<2:
            return None
        storage=ProofStorage(check)
        # Each group element stores its row permutation and both compact
        # physical-state and action-support index maps. This is a memory
        # admission, not an assumption that every candidate will exist.
        item=storage.tuple_bytes(n)+storage.tuple_bytes(n*m)+storage.tuple_bytes(len(moves))
        limit=maxsize//max(1,item)
        if storage.remaining is not None:
            limit=min(limit,storage.remaining//max(1,item))
        search=MatrixNormalizerSearch(root,n,m,moves,check)
        full=search.permutation_upper<=limit
        leased=(getattr(check,"remaining_seconds",None) is not None or
                getattr(check,"continuation",None) is not None)
        if not full and not leased:
            raise ProofUnavailable("MATRIX_NORMALIZER_SEARCH_LEASE")
        identity=tuple(range(n))
        positions=[]
        storage.refresh()
        if full:
            try:
                for p in search:
                    storage.retain(getsizeof(p)+sum(map(getsizeof,p)))
                    positions.append(p)
            except ProofUnavailable as exc:
                # Incomplete verified results are not a group. Preserve a
                # cyclic subgroup only if it can independently be admitted.
                full=False
                generator=next((p for p in positions if p!=identity and _permutation_order(p)<=limit),None)
                positions=[]
                storage.refresh()
                if generator is None:
                    raise exc
                else:
                    for q in _powers(generator):
                        tick()
                        storage.retain(getsizeof(q)+sum(map(getsizeof,q)))
                        positions.append(q)
            else:
                full=search.completed
        else:
            # An incomplete enumeration is not a group. Accept only the
            # whole cyclic subgroup of a certified nonidentity generator.
            search.exhaustive=False
            declined=False
            for p in search:
                if p==identity:
                    continue
                degree=_permutation_order(p)
                if degree<=limit:
                    for q in _powers(p):
                        tick()
                        storage.retain(getsizeof(q)+sum(map(getsizeof,q)))
                        positions.append(q)
                    break
                declined=True
            if not positions and declined:
                raise ProofUnavailable("MATRIX_NORMALIZER_SUBGROUP_STORAGE")
        if len(positions)<2:
            return None
        # Quotient work still needs its own finite capacity or lease.
        storage.refresh()
        bound=maxsize//storage.tuple_bytes(n*m)
        if storage.remaining is not None:
            bound=min(bound,storage.remaining//storage.tuple_bytes(n*m))
        columns=len({tuple(root[i*m+j] for i in range(n)) for j in range(m)})
        alphabet=(1<<64) if any(mod==0 for mod,_ in moves) else max(mod for mod,_ in moves)
        upper=_bounded_power(alphabet,n*columns,bound)
        if alphabet!=1<<64 and any(v<0 or v>=alphabet for v in root):
            upper+=1
        if upper>bound and not leased:
            raise ProofUnavailable("MATRIX_NORMALIZER_TRAVERSAL_LEASE")
        index={move:i for i,move in enumerate(moves)}
        group=[]
        for p in positions:
            tick()
            storage.retain(storage.tuple_bytes(n*m)+storage.tuple_bytes(len(moves)))
            mapping,labels=_action_map(root,n,m,moves,index,p,tick)
            if _image(root,mapping)!=root:
                raise RuntimeError("MATRIX_NORMALIZER_ROOT")
            group.append((mapping,labels))
        group=tuple(group)
        tested=search.tested
        del positions,search
        table=LocalTable(check)
        table.add(root)
        layers=[(root,)]
        seen={root}
        sizes=[]
        orbit_counts=[]
        applications=0
        while True:
            count=0
            following=[]
            layer_counts=[]
            for state in layers[-1]:
                tick()
                stabilizer=[]
                for mapping,pi in group:
                    tick()
                    if _image(state,mapping)==state:
                        stabilizer.append(pi)
                if not stabilizer or len(group)%len(stabilizer):
                    raise RuntimeError("MATRIX_NORMALIZER_STABILIZER")
                orbit_count=len(group)//len(stabilizer)
                count+=orbit_count
                layer_counts.append(orbit_count)
                covered=set()
                for i,(mod,a) in enumerate(moves):
                    if i in covered:
                        continue
                    tick()
                    covered.update(pi[i] for pi in stabilizer)
                    child=tuple(GraphDefinition._multiply(a,state,n,m,mod))
                    applications+=1
                    best=None
                    for mapping,_ in group:
                        tick()
                        image=_image(child,mapping)
                        if best is None or image<best:
                            best=image
                    child=best
                    if child not in seen:
                        table.add(child,*child)
                        seen.add(child)
                        following.append(child)
                table.advance(seen,1)
            sizes.append(count)
            orbit_counts.append(tuple(layer_counts))
            if not following:
                break
            layers.append(tuple(following))
        # Lifts are disjoint orbits. Memoized lifting is optional, and
        # each orbit's exact cardinality provides its own memory bound.
        cap=max(max(c) for c in orbit_counts)
        if not archive:
            cap=min(cap,sample_limit)
        table.storage.refresh()
        lift_memo=False
        try:
            table.storage.fits(cap*table.storage.tuple_bytes(n*m))
            # Measure the bounded set container once rather than assume
            # a language-implementation-specific load factor.
            required=cap*table.storage.tuple_bytes(n*m)+getsizeof(set(range(cap)))
            table.storage.fits(required)
            lift_memo=True
        except (ProofUnavailable,MemoryError):
            pass
        return cls(group,tuple(layers),tuple(sizes),tested,full,applications,
                   tuple(orbit_counts),lift_memo)

