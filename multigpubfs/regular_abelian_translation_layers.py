"""Exact independent word metrics for arbitrary finite abelian factor maps."""
from dataclasses import dataclass
from math import gcd,lcm,prod
from sys import getsizeof
from .structural_storage import ProofStorage,ProofUnavailable,optional_proof
from .finite_domain_coordinates import _Lease
from .finite_regular_abelian_basis import acquire_abelian_index
from .incoming_credit import _modular_reduce
from .workload_geometry import _convolve_layers


@dataclass(frozen=True)
class RegularAbelianChart:
    rows:tuple
    moduli:tuple
    codes:tuple
    decoders:tuple
    modulus:int
    vectors:tuple
    verified:int
    work:int

    @property
    def width(self):return sum(map(len,self.moduli))

    def encode(self,local):
        q=self.modulus
        return tuple(a*(q//d) for i,ds,rows in zip(local,self.moduli,self.codes,strict=True)
                     for a,d in zip(rows[i],ds,strict=True))+(1,)

    def decode(self,vector):
        q=self.modulus
        if len(vector)!=self.width+1 or vector[-1]!=1:raise RuntimeError("REGULAR_ABELIAN_LAYER_ANCHOR")
        at=0;physical=[]
        for ds,decode,rows in zip(self.moduli,self.decoders,self.rows,strict=True):
            if any(vector[at+j]%(q//d) for j,d in enumerate(ds)):
                raise RuntimeError("REGULAR_ABELIAN_LAYER_IDEAL")
            key=tuple(vector[at+j]//(q//d) for j,d in enumerate(ds));at+=len(ds)
            index=decode.get(key)
            if index is None:raise RuntimeError("REGULAR_ABELIAN_LAYER_DECODE")
            physical.extend(rows[index])
        return tuple(physical)

    def graph(self,vectors,storage):
        from .graph_definition import GraphDefinition
        q=self.modulus;w=self.width+1
        if not 2<=q<=1<<31 or not w<1<<32:return None
        payload=len(vectors)*w*w*storage.pointer
        storage.fits(3*payload)
        moves=[]
        for v in vectors:
            storage.check();a=[0]*(w*w)
            for i,x in enumerate(v):a[i*w+i]=1;a[i*w+w-1]=x
            a[-1]=1;moves.append((a,q))
        storage.retain(payload)
        return GraphDefinition.matrix(w,1,moves,[0]*(w-1)+[1])


@dataclass(frozen=True)
class RegularAbelianProjectedLayers:
    chart:object
    plan:object
    cross_orbit:dict
    profile_count=0
    enumerated_states=0
    component_count=0
    component_states=0
    component_applications=0
    label_applications=0
    exponent_transitions=0
    core_states=0
    central_labels=0
    separator_peak_factors=0
    separator_peak_domain=0
    separator_profile_entries=0

    @property
    def domain(self):return self.plan.domain
    @property
    def profile_distance_upper_bound(self):return len(self.plan.layer_sizes())-1
    def layer_sizes(self):return self.plan.layer_sizes()
    def iter_layer_states(self,depth):
        for row in self.plan.iter_layer_states(depth):yield self.chart.decode(row)


@dataclass(frozen=True)
class RegularAbelianTranslationLayers:
    rows:tuple
    moduli:tuple
    decoders:tuple
    modulus:int
    vectors:tuple
    orders:tuple
    sizes:tuple
    domain:int
    cross_orbit:dict
    profile_count=0
    enumerated_states=0
    component_count=0
    component_states=0
    component_applications=0
    label_applications=0
    exponent_transitions=0
    core_states=0
    central_labels=0
    separator_peak_factors=0
    separator_peak_domain=0
    separator_profile_entries=0

    @property
    def profile_distance_upper_bound(self):return len(self.sizes)-1
    def layer_sizes(self):return self.sizes

    def iter_layer_states(self,depth):
        if not 0<=depth<len(self.sizes):return
        count=len(self.orders);suffix=[0]*(count+1)
        for i in range(count-1,-1,-1):suffix[i]=suffix[i+1]+self.orders[i]-1
        coeff=[0]*count
        def choices(i,remaining):
            return iter(range(max(0,remaining-suffix[i+1]),min(remaining,self.orders[i]-1)+1))
        stack=[(0,depth,choices(0,depth))];q=self.modulus
        while stack:
            i,remaining,choices_i=stack[-1];t=next(choices_i,None)
            if t is None:stack.pop();continue
            coeff[i]=t
            if i+1<count:
                stack.append((i+1,remaining-t,choices(i+1,remaining-t)));continue
            vector=tuple(sum(a*v[j] for a,v in zip(coeff,self.vectors))%q
                         for j in range(sum(map(len,self.moduli))))
            at=0;physical=[]
            for ds,decode,rows in zip(self.moduli,self.decoders,self.rows,strict=True):
                if any(vector[at+j]%(q//d) for j,d in enumerate(ds)):
                    raise RuntimeError("REGULAR_ABELIAN_LAYER_IDEAL")
                key=tuple(vector[at+j]//(q//d) for j,d in enumerate(ds));at+=len(ds)
                index=decode.get(key)
                if index is None:raise RuntimeError("REGULAR_ABELIAN_LAYER_DECODE")
                physical.extend(rows[index])
            yield tuple(physical)


@optional_proof
def acquire_regular_abelian_chart(rows,moves,storage):
    """Local charts are exact rooted orbits; no ambient Cartesian claim.

    A faithful regular abelian coordinate makes each actual label a
    literal translation. Independent cyclic generator subgroups have
    unique coefficients and an exact additive positive-word metric.
    """
    rows=tuple(rows);moves=tuple(moves);check=storage.check
    if not rows or len(moves)<2 or any(not r for r in rows):return None
    # Derive the optional local proof allowance from actual table reads,
    # at most log2(n) strictly growing subgroup generators, and the
    # triangular quotient dimension. Not a time or GPU-speed estimate.
    budget=0
    for row in rows:
        n=len(row);k=(n-1).bit_length()
        # Per-label permutation/commutation and final translation
        # verification; subgroup cosets and generator-order walks;
        # quotient code evaluation and optional CRT coordinate merges.
        budget+=len(moves)*(1+2*n*(k+1))+3*n*k+2*n*k*k+n
    lease=_Lease(budget,sum(map(len,rows)),storage)
    moduli=[];codes=[];decoders=[];local_translations=[];q=1;verified=0
    for f,values in enumerate(rows):
        check();n=len(values)
        if n==1:
            moduli.append(());codes.append(((),));decoders.append({():0})
            local_translations.append(((),)*len(moves));continue
        result=acquire_abelian_index((m[f] for m in moves),n,lease)
        if result is None:return None
        ds,index=result
        for d in ds:q=lcm(q,d)
        translations=[]
        for move in moves:
            local=move[f];delta=index[local[0]]
            for x,code in enumerate(index):
                lease.charge(1+len(ds));verified+=1
                if any((a+b)%m!=c for a,b,c,m in zip(code,delta,index[local[x]],ds,strict=True)):
                    return None
            translations.append(delta)
        storage.retain(getsizeof(index)+sum(map(getsizeof,index))+
                       n*5*storage.pointer+getsizeof(ds))
        moduli.append(ds);codes.append(index);decoders.append({v:i for i,v in enumerate(index)})
        local_translations.append(tuple(translations))
    if q<2:return None
    digits=tuple(d for ds in moduli for d in ds);r=len(digits);vectors=[]
    for label in range(len(moves)):
        check();vector=tuple(a*(q//d) for ds,table in zip(moduli,local_translations)
                             for a,d in zip(table[label],ds,strict=True))
        storage.retain(getsizeof(vector)+r*getsizeof(q)+storage.pointer)
        vectors.append(vector)
    return RegularAbelianChart(rows,tuple(moduli),tuple(codes),tuple(decoders),q,
                              tuple(vectors),verified,budget-lease.work)


@optional_proof
def compile_regular_abelian_translation_layers(rows,moves,storage):
    moves=tuple(dict.fromkeys(moves));check=storage.check
    chart=acquire_regular_abelian_chart(rows,moves,storage)
    if chart is None:return None
    rows=chart.rows;moduli=chart.moduli;decoders=chart.decoders;q=chart.modulus
    r=chart.width;vectors=tuple(dict.fromkeys(v for v in chart.vectors if any(v)))
    if len(vectors)<2:return None
    # Exact cardinality of the generated translation subgroup; the
    # product of all local factor sizes is merely an ambient upper.
    g=len(vectors);orders=[]
    for v in vectors:
        check();order=1
        for x in v:order=lcm(order,q//gcd(q,x))
        orders.append(order)
    domain=prod(orders)
    ambient=min(domain,prod(map(len,rows)))
    storage.fits(r*g*(storage.pointer+getsizeof(q)))
    matrix=tuple(v[j] for j in range(r) for v in vectors)
    # The matrix dimension gives the conservative per-elimination cost.
    # Do not spend more algebraic work than the exact candidate domain
    # would require in explicit joined map reads.
    direct=ambient*len(moves)*len(rows)
    used=chart.work
    if used>=direct:return None
    # Bound speculative elimination by its actual rectangular
    # input/reduction geometry as well as candidate useful work.
    # The candidate domain is not a lower bound until cardinalities agree.
    allowance=min(direct-used,r*g*(r+g))
    remaining=allowance
    def tick():
        nonlocal remaining
        check();remaining-=max(r,g)
        if remaining<=0:raise ProofUnavailable("REGULAR_ABELIAN_ELIMINATION_WORK")
    _,diag,_,_=_modular_reduce(matrix,r,q,tick,columns=g)
    subgroup=prod(q//gcd(q,d) for d in diag)
    acquired=used+allowance-remaining
    direct=subgroup*len(moves)*len(rows)
    if acquired>=direct:return None
    if subgroup!=domain:
        # Existing exact additive factor metrics handle dependent
        # generators on the new intrinsic product coordinates. Price
        # compulsory matrix lowering against the actual joined orbit.
        lowering=len(vectors)*(r+1)**2
        if acquired+lowering>=direct:return None
        graph=chart.graph(vectors,storage)
        if graph is None:return None
        from .cyclic_module_translation import CyclicModuleTranslationLayers
        from .additive_translation_product import AdditiveTranslationProductLayers
        plan=CyclicModuleTranslationLayers.compile(graph,check=check)
        if plan is None:plan=AdditiveTranslationProductLayers.compile(graph,check=check,paths=False)
        if plan is None:return None
        if plan.domain!=subgroup:raise RuntimeError("REGULAR_ABELIAN_PROJECTED_COUNT")
        facts=dict(method="regular_abelian_translation_product",modulus=q,
                   factor_digit_orders=[list(ds) for ds in moduli],generator_orders=orders,
                   subgroup_cardinality=subgroup,verified_local_label_cells=chart.verified,
                   compact_backend=plan.backend,precompact_candidate_geometry=acquired+lowering,
                   explicit_joined_map_reads=direct)
        return RegularAbelianProjectedLayers(chart,plan,facts)
    sizes=(1,);histogram_work=0
    for order in orders:
        check();width=len(sizes)+order-1
        histogram_work+=width
        if acquired+histogram_work>=direct:return None
        storage.fits(3*storage.tuple_bytes(width)+width*getsizeof(domain))
        sizes=tuple(_convolve_layers(sizes,(1,)*order,check));storage.refresh()
    if sum(sizes)!=domain:raise RuntimeError("REGULAR_ABELIAN_LAYER_COUNT")
    facts=dict(method="regular_abelian_translation_direct_sum",modulus=q,
               factor_digit_orders=[list(ds) for ds in moduli],generator_orders=orders,
               subgroup_cardinality=subgroup,verified_local_label_cells=chart.verified,
               accounted_candidate_geometry=acquired+histogram_work,
               explicit_joined_map_reads=direct)
    return RegularAbelianTranslationLayers(rows,tuple(moduli),tuple(decoders),q,
                                           tuple(vectors),tuple(orders),sizes,domain,facts)
