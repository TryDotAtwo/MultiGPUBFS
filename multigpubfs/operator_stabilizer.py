"""Exact operator orbits under a product of row-symmetric stabilizers."""
from array import array
from collections import Counter
from dataclasses import dataclass
from time import perf_counter, get_clock_info
from sys import getsizeof

from .structural_storage import ProofStorage, ProofUnavailable, optional_proof


def _conjugate(move, n, i, j, kind, swap=None):
    if swap is None:
        swap = list(range(n))
        swap[i], swap[j] = j, i
    if kind == "permutation":
        return tuple(swap[move[a]] for a in swap)
    mod, matrix = move
    return mod, tuple(matrix[a*n+b] for a in swap for b in swap)


class AnchorMaps:
    """Collect induced label maps during the mandatory normalizer test.

    If optional map space is refused, continue checking exact support
    membership, preserving the independent row-quotient proof.
    """
    def __init__(self, moves, n, kind, check, *, capture=True):
        self.moves = tuple(dict.fromkeys(moves))
        self.indices = {m:i for i,m in enumerate(self.moves)}
        self.n, self.kind = n, kind
        self.tick = check if check is not None else lambda: None
        self.capture = capture
        self.maps = {}
        self.storage = ProofStorage(check) if capture else None
        self.compact = len(self.moves) <= 1 << (8*array("I").itemsize)
        self.map_bytes = ((len(self.moves)*array("I").itemsize + array("I").__sizeof__())
                          if self.compact else
                          self.storage.tuple_bytes(len(self.moves)) if capture else 0)

    def verify(self, i, j):
        image = None
        if self.capture:
            try:
                self.storage.fits(self.map_bytes)
                image = array("I") if self.compact else []
            except (ProofUnavailable, MemoryError):
                self.capture = False
                self.maps.clear()
        swap = list(range(self.n))
        swap[i], swap[j] = j,i
        for move in self.moves:
            self.tick()
            child = _conjugate(move,self.n,i,j,self.kind,swap)
            other = self.indices.get(child)
            if other is None:
                return False
            if image is not None:
                try:
                    image.append(other)
                except MemoryError:
                    self.capture = False
                    self.maps.clear()
                    image = None
        if image is not None:
            try:
                retained = image if self.compact else tuple(image)
                self.storage.retain(getsizeof(retained))
                self.maps[i,j] = retained
            except (ProofUnavailable, MemoryError):
                self.capture = False
                self.maps.clear()
        return True

    @optional_proof
    def finish(self, blocks):
        if not self.capture or not self.maps:
            return None
        expected = {(block[0],j) for block in blocks for j in block[1:]}
        if self.maps.keys() != expected:
            return None
        return OperatorStabilizer.from_maps(blocks,self.maps,len(self.moves),self.tick)


@dataclass
class OperatorStabilizer:
    """Operator permutations for certified root-normalizing anchor swaps.

    The physical operator support is exact and deduplicated for distance
    layers. This cannot be used to count labeled words or return path labels.
    """
    blocks: tuple
    anchor_maps: dict
    labels: int
    pair_maps: dict

    @classmethod
    @optional_proof
    def from_maps(cls, blocks, maps, labels, check):
        storage = ProofStorage(check)
        pairs = {}
        for key, image in maps.items():
            if check is not None:
                check()
            count = sum(i < j for i,j in enumerate(image))
            compact = isinstance(image,array)
            storage.retain(2*count*image.itemsize + array("I").__sizeof__()
                           if compact else storage.tuple_bytes(2*count))
            sequence = (x for i,j in enumerate(image) if i<j for x in (i,j))
            pairs[key] = array("I",sequence) if compact else tuple(sequence)
            # Account for allocator rounding beyond the compulsory storage.
            nominal=2*count*image.itemsize + array("I").__sizeof__() if compact else storage.tuple_bytes(2*count)
            storage.retain(max(0,getsizeof(pairs[key])-nominal))
        return cls(blocks,maps,labels,pairs)

    @classmethod
    @optional_proof
    def compile(cls, moves, blocks, kind, check):
        collector = AnchorMaps(moves,sum(map(len,blocks)),kind,check)
        if len(collector.moves) != len(moves):
            raise ValueError("OPERATOR_SUPPORT_NOT_DISTINCT")
        for block in blocks:
            for j in block[1:]:
                if not collector.verify(block[0],j):
                    return None
        return collector.finish(blocks)

    def pattern(self, rows):
        """Equality partition in each certified root block, not row values."""
        groups = []
        for block in self.blocks:
            parts = {}
            for i in block:
                parts.setdefault(rows[i],[]).append(i)
            groups.append(tuple(tuple(row) for row in parts.values()))
        return tuple(groups)

    def schedule(self, pattern):
        """Only moved pairs, conjugated by an already certified map."""
        work = []
        for block, parts in zip(self.blocks,pattern):
            anchor = block[0]
            for part in parts:
                i = part[0]
                for j in part[1:]:
                    moved = self.pair_maps[(anchor,j)]
                    if moved:
                        left = None if i == anchor else self.anchor_maps[(anchor,i)]
                        work.append((left,moved))
        return tuple(work)

    def representatives(self, pattern, check=None, *, schedule=None, additional=()):
        """One label per exact orbit; no enumeration of the stabilizer."""
        schedule=self.schedule(pattern) if schedule is None else schedule
        return label_representatives(self.labels,schedule,check,additional=additional)


def label_representatives(labels,schedule,check=None,*,additional=()):
    """Exact label orbits from stabilizer generators, not group enumeration."""
    tick = check if check is not None else lambda: None
    parent = list(range(labels))
    size = [1]*labels

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a,b):
        a,b = find(a),find(b)
        if a != b:
            if size[a] < size[b]:
                a,b = b,a
            parent[b] = a
            size[a] += size[b]

    for left,pairs in schedule:
        tick()
        if left is None:
            for k in range(0,len(pairs),2):
                union(pairs[k],pairs[k+1])
        else:
            # Transport moved pairs of (a j) through (a i).
            # This is precisely conjugation by (a i), including all
            # fixed labels, which need not be scanned.
            for k in range(0,len(pairs),2):
                union(left[pairs[k]],left[pairs[k+1]])
    for image,corrections in additional:
        tick()
        for i,j in enumerate(image):
            tick()
            for correction in corrections:
                j=correction[j]
            union(i,j)
    result, seen = [], set()
    for label in range(labels):
        root = find(label)
        if root not in seen:
            seen.add(root)
            result.append(label)
    return tuple(result)


class _Rates:
    def __init__(self):
        self.count=0
        self.total=0.0
        self.minimum=float("inf")
        self.maximum=0.0

    def observe(self, value):
        self.count+=1
        self.total+=value
        self.minimum=min(self.minimum,value)
        self.maximum=max(self.maximum,value)

    @property
    def mean(self):
        return self.total/self.count if self.count else None


class StabilizerDispatch:
    """Measure productive grouping/generation on this very graph.

    An admitted map already exists from proof. First productive grouping
    establishes observations; subsequent uncached patterns compare posterior
    means of observed unit costs and merge yield, bounded by the exact
    maximum and single-involution minimum. No assumed device transfer.
    """

    def __init__(self, stabilizer, check):
        self.stabilizer=stabilizer
        self.check=check
        self.storage=ProofStorage(check)
        self.cache={}
        self.group_rate,self.gen_rate,self.merge_rate=_Rates(),_Rates(),_Rates()
        self.decisions=Counter()
        self.group_seconds=0.0
        self.labels=stabilizer.labels

    def choose(self, rows):
        entered=perf_counter()
        try:
            pattern=self.stabilizer.pattern(rows)
            if pattern in self.cache:
                self.decisions["cache"]+=1
                return self.cache[pattern]
            schedule=self.stabilizer.schedule(pattern)
            if not schedule:
                self.decisions["trivial"]+=1
                return range(self.labels)
            pairs=sum(len(p)//2 for _,p in schedule)
            lower=max(len(p)//2 for _,p in schedule)
            upper=min(self.labels-1,pairs)
            # One parent initialization, one size initialization, one final
            # label scan, plus actual pair and conjugation-index work.
            work=3*self.labels+pairs+sum(len(p) for left,p in schedule if left is not None)
            if self.group_rate.count and self.gen_rate.count and self.merge_rate.count:
                expected=min(upper,max(lower,self.merge_rate.mean*pairs))
                # Bootstrap means over observed productive state batches.
                # Even the optimistic observed price is not a guarantee.
                if (self.group_rate.minimum*work >= self.gen_rate.maximum*upper
                        or self.group_rate.mean*work >= self.gen_rate.mean*expected):
                    self.decisions["price_deferred"]+=1
                    return range(self.labels)
            started=perf_counter()
            labels=self.stabilizer.representatives(pattern,self.check,schedule=schedule)
            seconds=perf_counter()-started
            if seconds > get_clock_info("perf_counter").resolution:
                self.group_rate.observe(seconds/work)
                self.merge_rate.observe((self.labels-len(labels))/pairs)
            self.decisions["grouped"]+=1
            # Cached exact pattern is a reusable result; no fixed cache size.
            try:
                self.storage.refresh()
                required=(self.storage.tuple_bytes(len(labels))+self.storage.tuple_bytes(len(pattern))
                          +sum(self.storage.tuple_bytes(len(part))
                               +sum(self.storage.tuple_bytes(len(group)) for group in part)
                               for part in pattern))
                self.storage.retain(required)
                self.cache[pattern]=labels
            except (ProofUnavailable,MemoryError):
                pass
            return labels
        except (ProofUnavailable,MemoryError):
            # Optional grouping must not invalidate the exact direct path.
            self.decisions["resource_deferred"]+=1
            return range(self.labels)
        finally:
            self.group_seconds+=perf_counter()-entered

    def observe(self, count, seconds):
        if count and seconds > get_clock_info("perf_counter").resolution:
            self.gen_rate.observe(seconds/count)
