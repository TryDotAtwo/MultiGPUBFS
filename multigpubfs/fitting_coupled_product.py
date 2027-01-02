"""Exact invariant module splitting for *shared* affine label actions.

Discover Fitting decompositions from the actual operators. A split is
admitted only when both summands are invariant under every label. The
existing shared-profile engine then solves distances on the projected
local maps; a Cartesian hull is never asserted reachable.
"""
from dataclasses import dataclass,replace
from math import gcd,prod
from sys import getsizeof

from .affine_action_product import _source,_rooted_hull,_columns,_sparse_action,_apply
from .additive_translation_product import _solve,_finest_partition,_indices
from .future_image_credit import ModuleBasis
from .incoming_credit import _modular_reduce
from .rooted_ideal_key import least_ideal_key
from .matrix_coupled_layers import _MeasuredCoupledStorage,compile_projected_factor_maps
from .structural_storage import ProofProgress,ProofStorageExceeded,optional_proof


def _vectors(module,n):
    return tuple(tuple(module.values[i*module.columns+j] for i in range(n))
                 for j in range(module.columns))


def _module(q,n,columns,check):
    return ModuleBasis.compile(_columns(columns,n),n,len(columns),q,check)


def _invariant(module,operators,n,q,check):
    vectors=_vectors(module,n)
    for op in operators:
        check()
        values=tuple(_sparse_action(op,v,q) for v in vectors)
        if not module.image.contains(_columns(values,n),len(values),check):return False
    return True


def _fitting(module,n,q,step,operators,check,*,biases=None,first=None):
    """Compute im(T^k), ker(T^k) via stable images, without a group period."""
    original=_vectors(module,n)
    current=original;order=module.image.cardinality;k=0
    while True:
        check();following=first if k==0 and first is not None else tuple(step(v) for v in current);k+=1
        image=_module(q,n,following,check);size=image.image.cardinality
        if size>order:raise RuntimeError("FITTING_IMAGE_GROWTH")
        if size==1 or size==module.image.cardinality:return None
        if size==order:
            current=following
            break
        current=following;order=size
    # T^k is invertible on the stable image. Solve T^(2k)h'=T^k h;
    # T^k h' is the unique stable-image part of h.
    square=current
    for _ in range(k):
        check();square=tuple(step(v) for v in square)
    _,diag,left,_,right=_modular_reduce(_columns(square,n),n,q,check,
                    columns=len(square),transform=True,column_transform=True)
    if prod(q//gcd(q,x) for x in diag)!=order:raise RuntimeError("FITTING_STABILITY")
    def projection(t):
        coeff=_solve(q,diag,left,right,t,check)
        if coeff is None:raise RuntimeError("FITTING_IMAGE_SOLVE")
        return tuple(sum(a*v[j] for a,v in zip(coeff,current))%q for j in range(n))
    kernel=[]
    for h,t in zip(original,current):
        check();projected=projection(t)
        kernel.append(tuple((a-b)%q for a,b in zip(h,projected)))
    complement=_module(q,n,kernel,check)
    if image.image.cardinality*complement.image.cardinality!=module.image.cardinality:
        raise RuntimeError("FITTING_DIRECT_SUM")
    # The image and complement sum to H by explicit reconstruction of
    # every original generator. Equal cardinality proves trivial intersection.
    if not _invariant(image,operators,n,q,check) or not _invariant(complement,operators,n,q,check):
        return None
    if biases is None:return image,complement,k
    a_bias=[];b_bias=[]
    for b in biases:
        check();t=b
        for _ in range(k):t=step(t)
        a=projection(t);rest=tuple((x-y)%q for x,y in zip(b,a))
        if not image.image.contains(a,1,check) or not complement.image.contains(rest,1,check):
            raise RuntimeError("FITTING_BIAS_PARTITION")
        a_bias.append(a);b_bias.append(rest)
    return image,complement,k,tuple(a_bias),tuple(b_bias)


def _active_labels(part,biases,operators,n,q,check):
    basis=_vectors(part,n);out=set()
    for i,(op,b) in enumerate(zip(operators,biases)):
        check()
        if any(b) or any(any(_sparse_action(op,v,q)) for v in basis):out.add(i)
    return frozenset(out)



def _bias_partition(module,n,q,operators,biases,check,storage):
    """Finest invariant direct sum in which each root bias is local.

    H_g = R[D_1,...,D_G] b_g. These cyclic invariant submodules
    generate H. Minimal additive dependencies force merges, while
    every resulting summand is invariant under all shared operators.
    """
    groups=[];members=[];hcount=module.image.cardinality
    distinct=sorted((i for i,b in enumerate(biases) if any(b)),key=lambda i:gcd(q,*biases[i]))
    for i in distinct:
        check();b=biases[i]
        owner=next((j for j,m in enumerate(groups) if m.image.contains(b,1,check)),None)
        if owner is not None:
            members[owner].append(i);continue
        m=_module(q,n,(b,),check)
        while True:
            old=m.image.cardinality
            for op in operators:
                check()
                vectors=_vectors(m,n)
                add=tuple(_sparse_action(op,v,q) for v in vectors)
                if m.image.contains(_columns(add,n),len(add),check):continue
                m=_module(q,n,tuple(dict.fromkeys((*vectors,*add))),check)
                if m.image.cardinality==hcount:return None
            if m.image.cardinality==old:break
            if m.image.cardinality<old:raise RuntimeError("FITTING_BIAS_CLOSURE")
        if m.image.cardinality==hcount:return None
        groups.append(m);members.append([i]);storage.refresh()
    if len(groups)<2:return None
    bases=tuple(_vectors(m,n) for m in groups)
    orders=tuple(m.image.cardinality for m in groups)
    cache={0:1,**{1<<i:x for i,x in enumerate(orders)}}
    def cardinality(mask):
        check()
        if mask in cache:return cache[mask]
        cols=tuple(dict.fromkeys(v for i in _indices(mask) for v in bases[i]))
        storage.fits(n*len(cols)*(storage.pointer+getsizeof(q)))
        _,d,_,_=_modular_reduce(_columns(cols,n),n,q,check,columns=len(cols))
        size=prod(q//gcd(q,x) for x in d)
        try:storage.retain(getsizeof(mask)+getsizeof(size)+4*storage.pointer);cache[mask]=size
        except ProofStorageExceeded:pass
        return size
    if cardinality((1<<len(groups))-1)!=hcount:raise RuntimeError("FITTING_BIAS_HULL")
    partition=_finest_partition(orders,cardinality,check)
    if len(partition)<2:return None
    out=[];zero=(0,)*n
    for mask in partition:
        check();ids=tuple(_indices(mask))
        m=groups[ids[0]] if len(ids)==1 else _module(q,n,
            tuple(dict.fromkeys(v for i in ids for v in bases[i])),check)
        if m.image.cardinality!=cardinality(mask) or not _invariant(m,operators,n,q,check):
            raise RuntimeError("FITTING_BIAS_INVARIANCE")
        owns={j for i in ids for j in members[i]}
        b=tuple(v if i in owns else zero for i,v in enumerate(biases))
        if any(not m.image.contains(v,1,check) for v in b):raise RuntimeError("FITTING_BIAS_LOCAL")
        out.append((m,b,_active_labels(m,b,operators,n,q,check)))
    return tuple(out)


def _split(module,n,q,operators,scalar_candidates,biases,check,storage):
    initial=_bias_partition(module,n,q,operators,biases,check,storage)
    active=_active_labels(module,biases,operators,n,q,check)
    pending=list(initial) if initial is not None else [(module,biases,active)]
    done=[];evidence=[]
    if initial is not None:
        evidence.append(dict(operator="invariant-bias-span",parent_order=module.image.cardinality,
                             orders=[x[0].image.cardinality for x in initial]))
    while pending:
        check();part,part_bias,active=pending.pop();size=part.image.cardinality
        if size==1:continue
        if part.columns==0:raise RuntimeError("FITTING_EMPTY_MODULE")
        basis=_vectors(part,n);seen=set();result=None
        candidates=[("linear",g,lambda v,op=op:tuple((a+b)%q for a,b in zip(v,_sparse_action(op,v,q))))
                    for g,op in enumerate(operators) if any(op)]
        candidates.extend(("delta",g,lambda v,op=op:_sparse_action(op,v,q))
                          for g,op in enumerate(operators) if any(op))
        candidates.extend(("scalar",d,lambda v,d=d:tuple(d*x%q for x in v)) for d in scalar_candidates)
        other=frozenset().union(*(x[2] for x in (*pending,*done)))
        private=active-other if pending or done else frozenset()
        for kind,value,step in candidates:
            check();signature=tuple(step(v) for v in basis)
            if signature in seen:continue
            charge=len(signature)*(storage.tuple_bytes(n)+n*getsizeof(q))+storage.pointer
            if storage.remaining is None or charge<=storage.remaining:
                storage.retain(charge);seen.add(signature)
            split=_fitting(part,n,q,step,operators,check,biases=part_bias,first=signature)
            if split is not None:
                a,b,k,ba,bb=split
                aa=_active_labels(a,ba,operators,n,q,check)
                ab=_active_labels(b,bb,operators,n,q,check)
                if aa|ab!=active:raise RuntimeError("FITTING_LABEL_SUPPORT")
                if private&aa&ab:continue
                result=split
                evidence.append(dict(operator=kind,index=value,power=k,
                    parent_order=size,orders=[a.image.cardinality,b.image.cardinality]))
                pending.extend(((b,bb,ab),(a,ba,aa)));break
        if result is None:done.append((part,part_bias,active))
        storage.refresh()
    return tuple(done),tuple(evidence)

def _local_maps(q,width,moves,storage):
    check=storage.check
    unique=tuple(dict.fromkeys(moves));ids={move:i for i,move in enumerate(unique)}
    root=(0,)*width;states=[root];seen={root:0};maps=[[] for _ in unique]
    storage.retain(getsizeof(root)+getsizeof(seen)+getsizeof(states))
    progress=ProofProgress(check);prior=getsizeof(seen)
    for i,state in enumerate(states):
        check()
        for g,move in enumerate(unique):
            check();child=_apply(state,move,q);j=seen.get(child)
            if j is None:
                storage.retain(getsizeof(child)+sum(map(getsizeof,child))+2*storage.pointer+getsizeof(i))
                j=seen[child]=len(states);states.append(child)
            storage.retain(storage.pointer);maps[g].append(j)
        if getsizeof(seen)!=prior:storage.refresh();prior=getsizeof(seen)
        progress.advance(len(unique),(len(states)-i-1)*len(unique))
    storage.fits(len(unique)*storage.tuple_bytes(len(states)))
    maps=tuple(tuple(m) for m in maps)
    return states,tuple(maps[ids[move]] for move in moves)


@dataclass(frozen=True)
class FittingCoupledLayers:
    plan:object
    start:tuple
    modulus:int
    charts:tuple
    splits:tuple
    hull_orders:tuple

    backend="analytic_fitting_coupled_product"

    def __getattr__(self,name):return getattr(self.plan,name)

    def iter_layer_states(self,depth):
        for row in self.plan.iter_layer_states(depth):
            out=list(self.start)
            for pos,decoder in self.charts:
                local=tuple(row[i] for i in pos)
                for j,terms in enumerate(decoder):
                    out[j]=(out[j]+sum(a*x for a,x in zip(terms,local)))%self.modulus
            yield tuple(out)


@dataclass(frozen=True)
class FittingMapModel:
    start:tuple
    modulus:int
    positions:tuple
    states:tuple
    maps:tuple
    charts:tuple
    splits:tuple
    hull_orders:tuple
    solve:object=None
    column_chart:object=None

    @property
    def physical_start(self):
        return tuple(self.column_chart.expand(self.start)) if self.column_chart is not None else self.start

    def target_codes(self,target,indices,check):
        q=self.modulus;target=tuple(target)
        if self.column_chart is not None:
            try:target=tuple(self.column_chart.project(target))
            except ValueError:return None
        if len(target)!=len(self.start) or any(not 0<=x<q for x in target):return None
        diag,left,right,divisors=self.solve
        delta=tuple((a-b)%q for a,b in zip(target,self.start))
        coeff=_solve(q,diag,left,right,delta,check)
        if coeff is None:return None
        local=[];at=0
        for div in divisors:
            check();local.append(tuple(a*b%q for a,b in zip(coeff[at:at+len(div)],div)));at+=len(div)
        out=list(self.start)
        for v,(_,decoder) in zip(local,self.charts):
            check()
            for j,row in enumerate(decoder):out[j]=(out[j]+sum(a*b for a,b in zip(row,v)))%q
        if tuple(out)!=target:return None
        codes=tuple(index.get(v) for index,v in zip(indices,local))
        return None if None in codes else codes


@optional_proof
def compile_fitting_maps(graph,check=None,*,storage=None,paths=False,require_hidden=False,
                         require_private=False,early_witnesses=None,_acquire_columns=True):
    if graph.action_kind!="matrix" or graph.generator_count<2:return None
    storage=storage if storage is not None else _MeasuredCoupledStorage(check);check=storage.check
    if _acquire_columns and graph._data["action"]["cols"]>1:
        from .residue_column_product import compile_residue_column_chart
        chart=compile_residue_column_chart(graph,check)
        if chart is not None:
            model=compile_fitting_maps(chart.graph,check,storage=storage,paths=paths,
                require_hidden=require_hidden,require_private=require_private,
                early_witnesses=early_witnesses,_acquire_columns=False)
            return replace(model,column_chart=chart) if model is not None else None
    source=_source(graph,check,storage)
    if source is None:return None
    q,start,labels=source;n=len(start)
    ideals=least_ideal_key(q,n,labels,check).divisors
    hull,hcount=_rooted_hull(q,n,labels,ideals,storage,check)
    if not hull:return None
    module=_module(q,n,hull,check)
    if module.image.cardinality!=hcount:raise RuntimeError("FITTING_HULL")
    operators=[];biases=[];scalars=set()
    for rows in labels:
        check();lookup={i:(b,t) for i,b,t in rows}
        b=tuple(lookup.get(i,(0,()))[0] for i in range(n))
        t=tuple(lookup.get(i,(0,()))[1] for i in range(n))
        biases.append(b);operators.append(t)
        for x in b:
            d=gcd(x,q)
            if 1<d<q:scalars.add(d)
        for row in t:
            for _,a in row:
                d=gcd(a,q)
                if 1<d<q:scalars.add(d)
    for v in hull:
        d=gcd(q,*v)
        if 1<d<q:scalars.add(d)
    groups,splits=_split(module,n,q,tuple(operators),tuple(sorted(scalars)),tuple(biases),check,storage)
    if len(groups)<2:return None
    # Independent private-label products already have an exact cheaper
    # route. This compiler exists for genuinely synchronized actions.
    support=tuple(sum(g in active for _,_,active in groups) for g in range(len(labels)))
    if not any(x>1 for x in support):return None
    if require_private and not any(x==1 for x in support):return None
    if early_witnesses is not None and not any(support[g]==1 for g in early_witnesses):
        return None
    if prod(m.image.cardinality for m,_,_ in groups)!=hcount:raise RuntimeError("FITTING_PARTITION")
    if require_hidden:
        # A shared physical coordinate proves that this direct sum is
        # not already the disjoint physical-row decomposition.
        seen=set();overlap=False
        for group,_,_ in groups:
            check()
            support={i for i in range(n) if any(group.values[i*group.columns:(i+1)*group.columns])}
            overlap|=bool(seen&support);seen.update(support)
        if not overlap:return None
    # The split tree already acquired the unique projected biases.
    # Independently verify their sum, not another global matrix solve.
    for i,b in enumerate(biases):
        check()
        if tuple(sum(v[i][j] for _,v,_ in groups)%q for j in range(n))!=b:
            raise RuntimeError("FITTING_BIAS_SOLVE")
    positions=[];states=[];maps=[];charts=[];offset=0
    target_basis=[];target_divisors=[]
    for group,part_bias,_ in groups:
        check();storage.refresh()
        _,d,u,w=_modular_reduce(group.values,n,q,check,columns=group.columns,transform=True,basis=True)
        act=tuple((i,gcd(q,x)) for i,x in enumerate(d) if gcd(q,x)<q)
        width=len(act);div=tuple(v for _,v in act)
        decode=tuple(tuple(row[i] for i,_ in act) for row in w)
        projection=tuple(tuple(u[i]) for i,_ in act)
        def encode(v):return tuple(sum(a*x for a,x in zip(row,v))%q for row in projection)
        def lift(v):return tuple(sum(a*x for a,x in zip(row,v))%q for row in decode)
        generated=tuple(tuple(row[k]*div[k]%q for row in decode) for k in range(width))
        if any(encode(v)!=tuple(div[k] if i==k else 0 for i in range(width))
               for k,v in enumerate(generated)):raise RuntimeError("FITTING_CHART")
        moves=[]
        for op,bias in zip(operators,part_bias):
            check()
            b=encode(bias)
            if lift(b)!=bias or any(x%d for x,d in zip(b,div)):raise RuntimeError("FITTING_LOCAL_BIAS")
            cols=tuple(encode(_sparse_action(op,tuple(row[k] for row in decode),q)) for k in range(width))
            for k,v in enumerate(generated):
                delta=tuple(x*div[k]%q for x in cols[k])
                if lift(delta)!=_sparse_action(op,v,q) or any(x%d for x,d in zip(delta,div)):
                    raise RuntimeError("FITTING_LOCAL_INTERTWINING")
            moves.append(tuple((b[j],tuple((k,(cols[k][j]+int(j==k))%q) for k in range(width)
                                           if (cols[k][j]+int(j==k))%q)) for j in range(width)))
        local_states,local_maps=_local_maps(q,width,moves,storage)
        if len(local_states)<2:
            # A nonzero invariant summand of the exact rooted hull cannot
            # have only its root in the projected reachable orbit.
            raise RuntimeError("FITTING_ROOT_HULL_FACTOR")
        if paths:
            target_basis.extend(generated);target_divisors.append(div)
        pos=tuple(range(offset,offset+width));offset+=width
        positions.append(pos);states.append(local_states);maps.append(local_maps);charts.append((pos,decode))
    if len(states)<2:return None
    solve=None
    if paths:
        _,d,u,_,v=_modular_reduce(_columns(target_basis,n),n,q,check,columns=len(target_basis),
                                    transform=True,column_transform=True)
        if prod(q//gcd(q,x) for x in d)!=hcount:raise RuntimeError("FITTING_TARGET_SPAN")
        solve=(d,u,v,tuple(target_divisors))
    return FittingMapModel(start,q,tuple(positions),tuple(states),tuple(maps),tuple(charts),
                           splits,tuple(g.image.cardinality for g,_,_ in groups),solve)


@optional_proof
def compile_fitting_coupled_product(graph,check=None,*,evidence=None,early_witnesses=None):
    storage=_MeasuredCoupledStorage(check)
    model=compile_fitting_maps(graph,storage.check,storage=storage,early_witnesses=early_witnesses)
    if model is None:return None
    width=sum(map(len,model.positions))
    plan=compile_projected_factor_maps((0,)*width,model.positions,model.states,model.maps,storage,evidence=evidence)
    if plan is None:return None
    result=FittingCoupledLayers(plan,model.start,model.modulus,model.charts,model.splits,model.hull_orders)
    if model.column_chart is not None:
        from .residue_column_product import ResidueColumnProduct
        result=ResidueColumnProduct(result,model.column_chart)
    return result
