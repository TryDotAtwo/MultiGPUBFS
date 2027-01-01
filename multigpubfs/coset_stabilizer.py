"""State stabilizer extension via certified block-coset witnesses."""
from collections import Counter,defaultdict,deque
from time import perf_counter,get_clock_info
from sys import getsizeof
from .operator_stabilizer import label_representatives,_Rates
from .structural_storage import ProofStorage,ProofUnavailable


def correcting_position(rows,image,blocks):
    """Find an exact within-block permutation s with image[s]=rows."""
    s=[None]*len(rows)
    for block in blocks:
        sources=defaultdict(deque)
        for i in block:
            sources[image[i]].append(i)
        for i in block:
            choices=sources[rows[i]]
            if not choices:
                return None
            s[i]=choices.popleft()
    return tuple(s)


def anchor_swaps(s,blocks):
    """Decompose a within-block map into previously certified swaps."""
    current=list(range(len(s)))
    inverse=list(range(len(s)))
    for block in blocks:
        anchor=block[0]
        for i in block:
            if current[i]==s[i]:
                continue
            j=inverse[s[i]]
            a,b=current[i],current[j]
            current[i],current[j]=b,a
            inverse[a],inverse[b]=j,i
            if i==anchor:
                yield anchor,j
            elif j==anchor:
                yield anchor,i
            else:
                yield anchor,i
                yield anchor,j
                yield anchor,i


def witnesses(cosets,rows,stabilizer,check=None):
    """Yield coset index and within-block correction anchor swaps.

    If T maps the K orbit of x to itself, a pure row permutation s
    with T(x)[s]=x makes s∘T an actual state stabilizer. Induced labels
    compose in the same execution order. No action word multiplicity
    or path-label contract is inferred from these orbits.
    """
    tick=check if check is not None else lambda:None
    for k,mapping in enumerate(cosets.maps):
        tick()
        p,q=mapping
        if all(i==j for i,j in enumerate(p)):
            continue
        image=cosets.image(rows,mapping)
        if image==rows:
            yield k,()
        elif q is not None and stabilizer is not None:
            # A pure block permutation with no relabel preserves row sort
            # order; if unequal it cannot stabilize this K orbit.
            s=correcting_position(rows,image,cosets.blocks)
            if s is not None:
                yield k,tuple(anchor_swaps(s,cosets.blocks))


def generator_witnesses(cosets,witness_list,storage,check=None):
    """Retain a generating subset of the certified quotient stabilizer.

    The generated lift group may differ by K-stabilizer elements. When
    those are included in the same label union, the full induced orbit
    partition is unchanged. Otherwise this remains a sound subset.
    """
    tick=check if check is not None else lambda:None
    if len(witness_list)<2 or cosets.block_permutations is None:
        return witness_list
    n=len(cosets.blocks)
    # Closure remains a subgroup of the already finite admitted group.
    storage.fits(cosets.order*storage.tuple_bytes(n))
    identity=tuple(range(n))
    closure={identity}
    generators=[]
    chosen=[]
    for witness in witness_list:
        p=cosets.block_permutations[witness[0]]
        if p in closure:
            continue
        generators.append(p)
        chosen.append(witness)
        # The new generator can send any old closure element to a new
        # position. Explore right products until closure is exact.
        queue=deque(closure)
        while queue:
            tick()
            current=queue.popleft()
            for g in generators:
                product=tuple(current[i] for i in g)
                if product not in closure:
                    closure.add(product)
                    queue.append(product)
                    if len(closure)>cosets.order:
                        raise RuntimeError("COSET_GENERATOR_CLOSURE")
    return tuple(chosen)


class CosetStabilizerDispatch:
    """Measured optional union of already proved label generators."""
    def __init__(self,cosets,stabilizer,labels,check,base_dispatch=None):
        self.cosets,self.stabilizer,self.labels=cosets,stabilizer,labels
        self.check=check
        self.storage=ProofStorage(check)
        self.cache={}
        self.group_rate,self.saved_rate,self.detect_rate=_Rates(),_Rates(),_Rates()
        self.generator_rate=_Rates()
        self.gen_rate=base_dispatch.gen_rate if base_dispatch is not None else _Rates()
        self.own_generation=base_dispatch is None
        self.stats=Counter()
        self.seconds=0.0
        self.saved_labels=0

    def choose(self,rows,base):
        entered=perf_counter()
        upper=len(base)-1
        try:
            if upper<=0 or self.cosets.label_maps is None:
                self.stats["no_opportunity"]+=1
                return base
            # Before constructing witnesses, even the optimistic observed
            # detection price must fit the maximum possible saved work.
            if (self.detect_rate.count and self.gen_rate.count and
                    self.detect_rate.minimum>=upper*self.gen_rate.maximum):
                self.stats["detection_price_deferred"]+=1
                return base
            begun=perf_counter()
            extra=tuple(witnesses(self.cosets,rows,self.stabilizer,self.check))
            self.detect_rate.observe(perf_counter()-begun)
            if not extra:
                self.stats["trivial"]+=1
                return base
            pattern=self.stabilizer.pattern(rows) if len(base)<self.labels and self.stabilizer is not None else None
            signature=(pattern,extra)
            if signature in self.cache:
                result=self.cache[signature]
                self.stats["cache"]+=1
                self.saved_labels+=len(base)-len(result)
                return result
            schedule=self.stabilizer.schedule(pattern) if pattern is not None else ()
            # When the complete witness list is longer than one, a
            # smaller generator basis may avoid scanning every operator
            # for every stabilizing coset. Admission is measured against
            # actual same-graph label-union work, never group names.
            all_extra=extra
            if len(extra)>1 and self.cosets.block_permutations is not None:
                units=self.cosets.order*len(self.cosets.blocks)
                maximum_saved_work=sum(self.labels*(1+len(swaps)) for _,swaps in extra)
                affordable=(not self.generator_rate.count or not self.group_rate.count or
                            self.generator_rate.minimum*units <
                            self.group_rate.maximum*maximum_saved_work)
                if affordable:
                    started=perf_counter()
                    try:
                        self.storage.refresh()
                        reduced=generator_witnesses(self.cosets,extra,self.storage,self.check)
                        if len(reduced)<len(extra):
                            extra=reduced
                            self.stats["generator_maps_removed_in_plan"]+=len(all_extra)-len(extra)
                    except (ProofUnavailable,MemoryError):
                        self.stats["generator_resource_deferred"]+=1
                    self.generator_rate.observe((perf_counter()-started)/max(1,units))

            pairs=sum(len(p)//2 for _,p in schedule)
            work=3*self.labels+pairs+sum(len(p) for left,p in schedule if left is not None)
            work+=sum(self.labels*(1+len(swaps)) for _,swaps in extra)
            if self.group_rate.count and self.gen_rate.count and self.saved_rate.count:
                expected=self.saved_rate.mean*upper
                if (self.group_rate.minimum*work>=self.gen_rate.maximum*upper or
                        self.group_rate.mean*work>=self.gen_rate.mean*expected):
                    self.stats["group_price_deferred"]+=1
                    return base
            self.storage.refresh()
            self.storage.fits(2*self.storage.tuple_bytes(self.labels)+self.labels*getsizeof(self.labels))
            additional=tuple((self.cosets.label_maps[k],
                              tuple(self.stabilizer.anchor_maps[a] for a in swaps))
                             for k,swaps in extra)
            began=perf_counter()
            labels=label_representatives(self.labels,schedule,self.check,additional=additional)
            elapsed=perf_counter()-began
            if len(labels)>len(base):
                raise RuntimeError("COSET_STABILIZER_LOST_BASE_ORBITS")
            saved=len(base)-len(labels)
            if elapsed>get_clock_info("perf_counter").resolution:
                self.group_rate.observe(elapsed/work)
                self.saved_rate.observe(saved/upper)
            self.stats["grouped"]+=1
            self.saved_labels+=saved
            try:
                self.storage.retain(getsizeof(labels)+getsizeof(signature)
                                    +sum(getsizeof(swaps)+getsizeof(k) for k,swaps in extra))
                self.cache[signature]=labels
            except (ProofUnavailable,MemoryError):
                pass
            return labels
        except (ProofUnavailable,MemoryError):
            self.stats["resource_deferred"]+=1
            return base
        finally:
            self.seconds+=perf_counter()-entered

    def observe(self,count,seconds):
        if self.own_generation and count and seconds>get_clock_info("perf_counter").resolution:
            self.gen_rate.observe(seconds/count)

    def receipt(self):
        return dict(decisions=dict(self.stats),group_seconds=self.seconds,
                    saved_operator_applications=self.saved_labels,
                    captured_maps=len(self.cosets.label_maps or ()))
