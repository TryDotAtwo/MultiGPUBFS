"""Exact distance-only sleep sets for deterministic finite factor actions.

The maps must be total on their closed factor domains. Pair certificates
may omit commuting labels; no false positive is permitted.
"""
from sys import getsizeof
from .structural_storage import ProofProgress


def alias_independence(moves, storage):
    """Certify disjoint or identical nonidentity local actions in one pass.

    For each factor, conflicting labels are the nonidentity labels minus
    this map's exact alias class. Union conflicts over active factors.
    Unlike pairwise composition this needs no scan of all pairs/states.
    """
    check = storage.check
    n = len(moves)
    if n < 2:
        return (0,)*n
    all_labels = (1 << n)-1
    storage.retain(n*getsizeof(all_labels) + storage.tuple_bytes(n))
    conflicts = [0]*n
    for f, first in enumerate(moves[0]):
        check()
        identity = tuple(range(len(first)))
        classes = {}
        active = 0
        # The local compiler shares immutable map objects for identical
        # programs. Use that existing ownership as the alias certificate.
        # Distinct objects may also coincide, but are not assumed equal.
        for g, move in enumerate(moves):
            check()
            local = move[f]
            key = id(local)
            if key not in classes:
                storage.retain(3*storage.pointer+getsizeof(all_labels))
                classes[key] = 0 if local != identity else None
            mask = classes[key]
            if mask is not None:
                bit = 1 << g
                active |= bit
                classes[key] = mask | bit
        for g, move in enumerate(moves):
            check()
            mask = classes[id(move[f])]
            if mask is not None:
                conflicts[g] |= active & ~mask
        del classes
    storage.refresh()
    return tuple(all_labels & ~(conflict | (1 << g))
                 for g,conflict in enumerate(conflicts))


def _bits(mask):
    while mask:
        bit=mask & -mask
        mask^=bit
        yield bit.bit_length()-1


class ClassCommutation:
    """Exact proof work belongs to pairs of local *map classes*.

    A single local composition result covers the entire biclique of
    submitted labels sharing those maps. Unknown pairs remain conflicts.
    """
    def __init__(self,moves,storage,initial=None,*,bounded_catalogue=False):
        self.storage=storage
        check=storage.check
        self.n=len(moves)
        self.all_labels=(1<<self.n)-1
        self.initial=tuple(initial) if initial is not None else (0,)*self.n
        self.factors=[]
        self.candidates=[]
        self.resolved=set()
        self.input_reads=0
        self.read_bound=0
        self.reads=0
        self.checked=0
        self.commuting=0
        self.known_pairs=0
        self.pair_occurrences=0
        self.possible_occurrences=0
        self.stopped=False
        if not moves:
            self.conflicts=[]
            return
        registry={}
        known=set()
        for f,first in enumerate(moves[0]):
            check()
            ident=tuple(range(len(first)))
            # Use existing object aliases without hashing the map again;
            # distinct objects with the same exact value share a class.
            objects={}
            by_value={}
            class_of=[]
            maps=[]
            masks=[]
            for g,move in enumerate(moves):
                check()
                local=move[f]
                key=id(local)
                if key not in objects:
                    if local==ident:
                        objects[key]=-1
                    else:
                        j=by_value.get(local)
                        if j is None:
                            j=len(maps)
                            by_value[local]=j
                            maps.append(local)
                            masks.append(0)
                            self.input_reads+=len(local)
                        objects[key]=j
                j=objects[key]
                class_of.append(j)
                if j>=0:masks[j]|=1<<g
            active=0
            for mask in masks:active|=mask
            bad=[active & ~mask for mask in masks]
            storage.retain(storage.tuple_bytes(len(class_of))+
                           len(maps)*(3*storage.pointer+2*getsizeof(self.all_labels)))
            self.factors.append((class_of,maps,masks,bad))
            self.possible_occurrences+=len(maps)*(len(maps)-1)//2
        def occurrences():
            if not bounded_catalogue or self.possible_occurrences<=self.input_reads:
                for f,(_,maps,_,_) in enumerate(self.factors):
                    for i in range(len(maps)):
                        for j in range(i):
                            yield f,i,j
                return
            # Avoid a quadratic catalogue when a point query can buy
            # only input-linear metadata. Each row of sorted class
            # cardinalities is a monotone list of biclique potentials.
            # A heap merges the most promising occurrences lazily.
            from fractions import Fraction
            from heapq import heapify,heappop,heappush
            orders=[sorted(range(len(masks)),key=lambda i:-masks[i].bit_count())
                    for _,_,masks,_ in self.factors]
            heap=[]
            def item(f,i,j):
                _,maps,masks,_=self.factors[f]
                a,b=orders[f][i],orders[f][j]
                return (-Fraction(masks[a].bit_count()*masks[b].bit_count(),
                                  4*len(maps[a])),f,i,j)
            for f,order in enumerate(orders):
                for i in range(len(order)-1):
                    check()
                    heap.append(item(f,i,i+1))
            storage.retain(sum(map(getsizeof,heap))+getsizeof(heap))
            heapify(heap)
            issued=0
            while heap and issued<self.input_reads:
                check()
                _,f,i,j=heappop(heap)
                a,b=orders[f][i],orders[f][j]
                yield f,a,b
                issued+=1
                if j+1<len(orders[f]):
                    heappush(heap,item(f,i,j+1))
        for f,i,j in occurrences():
            check()
            _,maps,masks,_=self.factors[f]
            p,q=maps[i],maps[j]
            A,B=masks[i],masks[j]
            key=(p,q) if p<q else (q,p)
            if key not in registry:
                storage.retain(getsizeof(key)+getsizeof([])+2*storage.pointer)
            occurrence=(f,i,j,A.bit_count()*B.bit_count())
            storage.retain(getsizeof(occurrence)+storage.pointer)
            registry.setdefault(key,[]).append(occurrence)
            self.pair_occurrences+=1
            # A proof transfers even between different factors
            # with identical indexed local map-pair values.
            if initial is not None and any(initial[g]&B for g in _bits(A)):
                known.add(key)
        for key,occurrences in registry.items():
            check()
            if key in known:
                for f,i,j,_ in occurrences:
                    _,_,masks,bad=self.factors[f]
                    bad[i]&=~masks[j]
                    bad[j]&=~masks[i]
                self.known_pairs+=1
                continue
            cap=4*len(key[0])
            candidate=(key,cap,sum(x[3] for x in occurrences),tuple(occurrences))
            storage.retain(getsizeof(candidate)+storage.tuple_bytes(len(occurrences)))
            self.candidates.append(candidate)
            self.read_bound+=cap
        self.conflicts=[0]*self.n
        for g in range(self.n):
            self._recompute(g)
        storage.refresh()

    def _recompute(self,g):
        bad=0
        for classes,_,_,conflicts in self.factors:
            j=classes[g]
            if j>=0:bad|=conflicts[j]
        self.conflicts[g]=bad

    def relation(self):
        return tuple((self.all_labels & ~(bad | (1<<g))) | self.initial[g]
                     for g,bad in enumerate(self.conflicts))

    def refine(self,*,max_reads=None,accept=None):
        """Resolve all pairs, or best potential bicliques in a read lease.

        A bounded proof spends at most max_reads local integer-array
        accesses. Its priority is a possible removed-edge count per
        worst-case access, not a probability or runtime prediction.
        """
        check=self.storage.check
        if accept is not None and accept(self.relation()):
            self.stopped=True
            return self.relation()
        candidates=self.candidates
        if max_reads is not None:
            from fractions import Fraction
            candidates=sorted(candidates,key=lambda x:-Fraction(x[2],x[1]))
        for key,cap,_,occurrences in candidates:
            check()
            if id(key) in self.resolved:continue
            p,q=key
            if max_reads is not None and cap>max_reads-self.reads:
                continue
            agrees=True
            for x in range(len(p)):
                check()
                self.reads+=4
                if p[q[x]]!=q[p[x]]:
                    agrees=False
                    break
            self.storage.retain(getsizeof(id(key))+2*self.storage.pointer)
            self.resolved.add(id(key))
            self.checked+=1
            if not agrees:
                continue
            self.commuting+=1
            affected=0
            for f,i,j,_ in occurrences:
                _,_,masks,bad=self.factors[f]
                A,B=masks[i],masks[j]
                bad[i]&=~B
                bad[j]&=~A
                affected|=A|B
            if accept is not None:
                for g in _bits(affected):
                    check()
                    self._recompute(g)
                if accept(self.relation()):
                    self.stopped=True
                    break
        if accept is None:
            for g in range(self.n):
                check()
                self._recompute(g)
        return self.relation()

    def remaining_read_bound(self):
        return sum(cap for key,cap,_,_ in self.candidates if id(key) not in self.resolved)

    def evidence(self):
        return dict(commutation_class_pairs=len(self.candidates),
                    commutation_class_pair_occurrences=self.pair_occurrences,
                    commutation_class_possible_occurrences=self.possible_occurrences,
                    commutation_class_known_pairs=self.known_pairs,
                    commutation_class_input_reads=self.input_reads,
                    commutation_class_upper_reads=self.read_bound,
                    commutation_class_examined_pairs=self.checked,
                    commutation_class_commuting_pairs=self.commuting,
                    commutation_class_actual_reads=self.reads,
                    commutation_class_stopped_on_structure=self.stopped)


def certified_independence(moves,storage,*,initial=None):
    """Exact local composition relation, batched by identical map class."""
    return ClassCommutation(moves,storage,initial).refine()


def exact_joined_layers(moves, root, storage, independence=None):
    """Return ordinary exact physical layers and actual label applications.

    If using sleep sets, merge every same-layer arrival by intersection
    before expanding it. Seen entries from strictly earlier layers can be
    discarded. Callers requiring labeled path counts must not use this.
    """
    check = storage.check
    n = len(moves)
    all_labels = (1 << n)-1
    seen = {root}
    layers = [(root,)]
    masks = {root: 0} if independence is not None and any(independence) else None
    storage.retain(getsizeof(root)+storage.pointer)
    progress = ProofProgress(check)
    attempted = 0
    while True:
        following = {}
        previous_size = getsizeof(seen)
        previous_dict = getsizeof(following)
        pending = sum(n-masks[state].bit_count() for state in layers[-1]) if masks is not None else n*len(layers[-1])
        for state in layers[-1]:
            check()
            slept = masks[state] if masks is not None else 0
            awake = all_labels & ~slept
            work = awake.bit_count()
            while awake:
                check()
                bit = awake & -awake
                awake ^= bit
                g = bit.bit_length()-1
                move = moves[g]
                child = tuple(m[x] for m,x in zip(move,state))
                old = following.get(child)
                if old is None and child in seen:
                    continue
                mask = ((slept | (bit-1)) & independence[g]) if masks is not None else 0
                if old is None:
                    storage.retain(getsizeof(child)+3*storage.pointer+getsizeof(mask))
                    following[child] = mask
                    seen.add(child)
                    size = getsizeof(following)
                    if size != previous_dict:
                        storage.retain(size-previous_dict)
                        previous_dict = size
                    if getsizeof(seen) != previous_size:
                        storage.refresh()
                        previous_size = getsizeof(seen)
                elif masks is not None:
                    following[child] = old & mask
            attempted += work
            pending -= work
            progress.advance(work,pending)
        if not following:
            break
        storage.retain(storage.tuple_bytes(len(following)))
        layers.append(tuple(following))
        if masks is not None:
            masks = following
    return tuple(layers), attempted
