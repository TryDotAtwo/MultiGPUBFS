"""Exact layer quotient for finite root-compatible coordinate groups."""
from dataclasses import dataclass,field
from math import lcm
from sys import maxsize,getsizeof
from .structural_storage import ProofStorage, LocalTable, ProofUnavailable
from .operator_normalizer_search import MatrixNormalizerSearch, PermutationNormalizerSearch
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



def select_position_group(search,storage,limit,check,*,capture=False):
    """Exhaust an admitted search or return a whole certified cyclic subgroup.

    Optional label images are captured from the complete source palette.
    Failure to retain them never invalidates the certified position group.
    """
    tick=check if check is not None else lambda:None
    leased=(getattr(check,"remaining_seconds",None) is not None or
            getattr(check,"continuation",None) is not None)
    full=search.permutation_upper<=limit
    if not full and not leased:
        raise ProofUnavailable("MATRIX_NORMALIZER_SEARCH_LEASE")
    identity=tuple(range(search.rows))
    positions=[]
    images={}
    capturing=capture
    storage.refresh()

    def retain_position(p,image):
        nonlocal capturing
        storage.retain(getsizeof(p)+sum(map(getsizeof,p)))
        positions.append(p)
        if capturing:
            try:
                if image is None:
                    raise ProofUnavailable("NORMALIZER_LABEL_MAP_MISSING")
                storage.retain(getsizeof(image)+sum(map(getsizeof,image)))
                images[p]=image
            except (ProofUnavailable,MemoryError):
                capturing=False
                images.clear()
                storage.refresh()

    def retain_powers(generator,image):
        current=tuple(range(len(image))) if image is not None and capturing else None
        for q in _powers(generator):
            tick()
            retain_position(q,current)
            if current is not None and capturing:
                current=tuple(image[i] for i in current)
            else:
                current=None

    if full:
        try:
            for p in search:
                retain_position(p,getattr(search,"last_operator_map",None))
        except ProofUnavailable as exc:
            full=False
            generator=next((p for p in positions if p!=identity and _permutation_order(p)<=limit),None)
            image=images.get(generator)
            positions=[]
            images.clear()
            storage.refresh()
            if generator is None:
                raise exc
            retain_powers(generator,image)
        else:
            full=search.completed
    else:
        search.exhaustive=False
        declined=False
        for p in search:
            if p==identity:
                continue
            if _permutation_order(p)<=limit:
                retain_powers(p,getattr(search,"last_operator_map",None))
                break
            declined=True
        if not positions and declined:
            raise ProofUnavailable("MATRIX_NORMALIZER_SUBGROUP_STORAGE")
    return tuple(positions),full,(tuple(images[p] for p in positions) if capturing else None)


def _action_map(root,n,m,moves,index,p,tick,known_labels=None):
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
    labels=known_labels
    if labels is None:
        labels=[]
        for mod,a in moves:
            tick()
            labels.append(index[mod,tuple(a[p[i]*n+p[j]] for i in range(n) for j in range(n))])
    return (tuple(p[i]*m+q[j] for i in range(n) for j in range(m)),tuple(labels),None)


def _permutation_action_map(root,moves,index,p,tick,known_labels=None):
    n=len(root)
    q=[None]*(max(root)+1)
    inv=[0]*n
    for i,j in enumerate(p):
        inv[j]=i
        q[root[j]]=root[i]
    labels=known_labels
    if labels is None:
        labels=[]
        for move in moves:
            tick()
            labels.append(index[tuple(inv[move[p[i]]] for i in range(n))])
    return p,tuple(labels),tuple(q)


def _image(state,mapping,symbols=None):
    if symbols is None:
        return tuple(state[i] for i in mapping)
    return tuple(symbols[state[i]] for i in mapping)


@dataclass(frozen=True)
class ExplicitCoordinateLayers:
    group: tuple
    layers: tuple
    sizes: tuple
    search_tested: int
    full_group: bool
    applications: int
    orbit_counts: tuple
    lift_memo: bool
    lift_receipt: dict=field(default_factory=dict,compare=False)
    decode: tuple|None=None

    @property
    def backend(self):
        return ("analytic_explicit_matrix_normalizer" if self.decode is None
                else "analytic_explicit_permutation_normalizer")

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
            for k,(mapping,_,symbols) in enumerate(self.group):
                child=_image(state,mapping,symbols)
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
                    if any(child==_image(state,self.group[i][0],self.group[i][2]) for i in range(k)):
                        continue
                yield child if self.decode is None else tuple(self.decode[v] for v in child)
                emitted+=1
                if emitted==count:
                    break
            if emitted!=count:
                raise RuntimeError("MATRIX_NORMALIZER_LIFT_COUNT")

    @classmethod
    def compile(cls,graph,check,*,archive=False,sample_limit=1000):
        tick=check if check is not None else lambda:None
        action=graph._data["action"]
        if action["kind"]=="matrix":
            n,m=action["rows"],action["cols"]
            root=tuple(graph.start)
            moves=tuple(dict.fromkeys((g["modulo"],tuple(g["matrix"])) for g in action["generators"]))
            decode=None
            def successor(move,state):
                mod,a=move
                return tuple(GraphDefinition._multiply(a,state,n,m,mod))
            def make_search():
                return MatrixNormalizerSearch(root,n,m,moves,check)
            def make_map(p,index,known):
                return _action_map(root,n,m,moves,index,p,tick,known)
        elif action["kind"]=="permutation":
            n,m=action["degree"],1
            decode=tuple(dict.fromkeys(graph.start))
            encoding={v:i for i,v in enumerate(decode)}
            root=tuple(encoding[v] for v in graph.start)
            moves=tuple(dict.fromkeys(tuple(g) for g in action["generators"]))
            def successor(move,state):
                return tuple(state[i] for i in move)
            def make_search():
                return PermutationNormalizerSearch(root,moves,check)
            def make_map(p,index,known):
                return _permutation_action_map(root,moves,index,p,tick,known)
        else:
            return None
        if not moves or n<2:
            return None
        storage=ProofStorage(check)
        # Each group element stores its row permutation and both compact
        # physical-state and action-support index maps. This is a memory
        # admission, not an assumption that every candidate will exist.
        item=storage.tuple_bytes(n)+storage.tuple_bytes(n*m)+storage.tuple_bytes(len(moves))
        if decode is not None:
            item+=storage.tuple_bytes(len(decode))
        limit=maxsize//max(1,item)
        if storage.remaining is not None:
            limit=min(limit,storage.remaining//max(1,item))
        search=make_search()
        leased=(getattr(check,"remaining_seconds",None) is not None or
                getattr(check,"continuation",None) is not None)
        positions,full,captured=select_position_group(search,storage,limit,check,capture=True)
        if len(positions)<2:
            return None
        # Quotient work still needs its own finite capacity or lease.
        storage.refresh()
        bound=maxsize//storage.tuple_bytes(n*m)
        if storage.remaining is not None:
            bound=min(bound,storage.remaining//storage.tuple_bytes(n*m))
        if decode is None:
            columns=len({tuple(root[i*m+j] for i in range(n)) for j in range(m)})
            alphabet=(1<<64) if any(mod==0 for mod,_ in moves) else max(mod for mod,_ in moves)
            upper=_bounded_power(alphabet,n*columns,bound)
            if alphabet!=1<<64 and any(v<0 or v>=alphabet for v in root):
                upper+=1
        else:
            from collections import Counter
            from .permutation_coordinates import multiset_domain
            upper=multiset_domain(Counter(root).values(),check=tick)
        if upper>bound and not leased:
            raise ProofUnavailable("MATRIX_NORMALIZER_TRAVERSAL_LEASE")
        index=None if captured is not None else {move:i for i,move in enumerate(moves)}
        group=[]
        for k,p in enumerate(positions):
            tick()
            storage.retain(storage.tuple_bytes(n*m)+(storage.tuple_bytes(len(moves)) if captured is None else 0))
            if decode is not None:
                storage.retain(storage.tuple_bytes(len(decode)))
            mapping,labels,symbols=make_map(p,index,None if captured is None else captured[k])
            if _image(root,mapping,symbols)!=root:
                raise RuntimeError("MATRIX_NORMALIZER_ROOT")
            group.append((mapping,labels,symbols))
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
                for mapping,pi,symbols in group:
                    tick()
                    if _image(state,mapping,symbols)==state:
                        stabilizer.append(pi)
                if not stabilizer or len(group)%len(stabilizer):
                    raise RuntimeError("MATRIX_NORMALIZER_STABILIZER")
                orbit_count=len(group)//len(stabilizer)
                count+=orbit_count
                layer_counts.append(orbit_count)
                covered=set()
                for i,move in enumerate(moves):
                    if i in covered:
                        continue
                    tick()
                    covered.update(pi[i] for pi in stabilizer)
                    child=successor(move,state)
                    applications+=1
                    best=None
                    for mapping,_,symbols in group:
                        tick()
                        image=_image(child,mapping,symbols)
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
                   tuple(orbit_counts),lift_memo,decode=decode)


# Compatibility for earlier matrix-only consumers.
ExplicitMatrixLayers=ExplicitCoordinateLayers
