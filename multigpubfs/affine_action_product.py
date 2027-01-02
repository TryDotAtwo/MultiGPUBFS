"""Independent rooted affine actions via actual displacement subgroups.

H = span of reachable deviations is the least invariant module containing
the root biases. Every label displacement module U_g = <b_g> + D_g H
must lie in its factor. Cross-action and additive dependencies force
merges; remaining factors are independent even in overlapping physical
coordinates. Local orbits, not their additive hulls, are traversed.
"""
from dataclasses import dataclass
from math import gcd,prod
from sys import getsizeof

from .additive_translation_product import (
    AdditiveTranslationProductLayers,_GroupChart,_finest_partition,_indices)
from .incoming_credit import _modular_reduce
from .incoming_image_credit import _uniform_ring
from .rooted_ideal_key import least_ideal_key
from .rooted_flat_module import _components,_block_chart
from .structural_storage import LocalTable,ProofProgress,ProofStorage,ProofStorageExceeded,optional_proof
from .workload_geometry import _EnumeratedMatrixBlock,_local_limits,_convolve_layers


def _columns(vectors,n):
    return tuple(v[i] for i in range(n) for v in vectors)


def _sparse_action(rows,v,q):
    return tuple(sum(a*v[j] for j,a in row)%q for row in rows)


def _apply(state,move,q):
    return tuple((b+sum(a*state[j] for j,a in row))%q for b,row in move)


@dataclass(frozen=True)
class _LocalAffine(_EnumeratedMatrixBlock):
    @classmethod
    def compile(cls,seed,q,moves,limit,check,paths):
        if limit<1:return None
        table=LocalTable(check)
        layers=[(seed,)];distances={seed:0};parents={};incoming={}
        table.add(seed)
        while True:
            following=[]
            for state in layers[-1]:
                check()
                for move,label in moves.items():
                    child=_apply(state,move,q)
                    if child not in distances:
                        if len(distances)>=limit:return None
                        distances[child]=len(layers)
                        if paths:parents[child]=state,label
                        table.add(child,parents.get(child),*child)
                        following.append(child)
                    if paths:
                        if child not in incoming:
                            incoming[child]=set();table.add(incoming[child])
                        sources=incoming[child];size=getsizeof(sources);sources.add(state)
                        table.storage.retain(getsizeof(sources)-size)
            table.advance(distances,len(layers[-1]))
            if not following:return cls(tuple(range(len(seed))),seed,tuple(layers),distances if paths else {},parents,incoming)
            layers.append(tuple(following))


def _source(graph,check,storage):
    q=_uniform_ring(graph)
    if q is None or not graph._data["action"]["generators"][0]["modulo"]:return None
    start=tuple(graph.start);n=len(start)
    if any(not 0<=x<q for x in start):return None
    action=graph._data["action"];r,c=action["rows"],action["cols"]
    labels=[];progress=ProofProgress(check);total=len(action["generators"])
    for g in action["generators"]:
        check();a=g["matrix"];rows=[]
        for i in range(n):
            check();p,col=divmod(i,c)
            terms={j*c+col:a[p*r+j]%q for j in range(r) if a[p*r+j]%q}
            b=(sum(x*start[j] for j,x in terms.items())-start[i])%q
            terms[i]=(terms.get(i,0)-1)%q
            d=tuple(sorted((j,x) for j,x in terms.items() if x))
            if b or d:
                storage.retain(storage.tuple_bytes(3)+storage.tuple_bytes(len(d))+
                               len(d)*(storage.tuple_bytes(2)+2*getsizeof(q)))
                rows.append((i,b,d))
        labels.append(tuple(rows))
        progress.advance(n,n*(total-len(labels)))
    return q,start,tuple(labels)


def _basis(q,n,columns,check):
    if not columns:return (),1
    if len(columns)==1:
        div=gcd(q,*columns[0]);return tuple(columns),q//div
    _,d,u,w=_modular_reduce(_columns(columns,n),n,q,check,columns=len(columns),
                            transform=True,basis=True)
    active=tuple((i,gcd(q,x)) for i,x in enumerate(d) if gcd(q,x)<q)
    return tuple(tuple(row[i]*div%q for row in w) for i,div in active),prod(q//div for _,div in active)



def _rooted_hull(q,n,labels,ideals,storage,check):
    blocks,moves=_components(q,ideals,labels,check)
    hull=[]
    for block,rows in zip(blocks,moves):
        check()
        _,decoder,ds=_block_chart(q,block,ideals,rows,storage,check)
        for k,d in enumerate(ds):
            v=[0]*n
            for i,row in zip(block,decoder):
                v[i]=sum(a*d for j,a in row if j==k)%q
            storage.retain(storage.tuple_bytes(n)+n*getsizeof(q))
            hull.append(tuple(v))
    return tuple(hull),prod(q//gcd(q,*v) for v in hull)

@dataclass(frozen=True)
class AffineActionProductLayers(AdditiveTranslationProductLayers):
    backend="analytic_affine_action_product"

    hull_orders:tuple

    @classmethod
    @optional_proof
    def compile(cls,graph,*,check=None,paths=True,minimum_factors=2,_acquire_columns=True):
        if graph.action_kind!="matrix":return None
        check=check or (lambda:None);storage=ProofStorage(check)
        if _acquire_columns and graph._data["action"]["cols"]>1:
            from .residue_column_product import compile_residue_column_chart,ResidueColumnProduct
            chart=compile_residue_column_chart(graph,check)
            if chart is not None:
                plan=cls.compile(chart.graph,check=check,paths=paths,minimum_factors=minimum_factors,_acquire_columns=False)
                # Compressing columns preserves the full labeled graph,
                # so a failed candidate need not repeat the same proof
                # on the larger physical representation.
                return ResidueColumnProduct(plan,chart) if plan is not None else None
        source=_source(graph,check,storage)
        if source is None:return None
        q,start,labels=source;n=len(start)
        if len(labels)<2:return None
        ideals=least_ideal_key(q,n,labels,check).divisors
        # Translation-only actions already have lower-cost specialised solvers.
        if not any(a*ideals[j]%q for rows in labels for _,_,t in rows for j,a in t):return None
        hull,hcount=_rooted_hull(q,n,labels,ideals,storage,check)
        if not hull:return None
        zero=(0,)*n
        operators=[];biases=[];bases=[];orders=[];active_labels=[]
        # Each displacement module is compressed before cross-action tests.
        for label,rows in enumerate(labels):
            check();lookup={i:(b,t) for i,b,t in rows}
            bias=tuple(lookup.get(i,(0,()))[0] for i in range(n))
            terms=tuple(lookup.get(i,(0,()))[1] for i in range(n))
            cols={bias} if bias!=zero else set()
            for v in hull:
                check();d=_sparse_action(terms,v,q)
                if d!=zero:cols.add(d)
            if not cols:continue
            basis,order=_basis(q,n,sorted(cols),check)
            if order<=1:raise RuntimeError("AFFINE_ACTION_EMPTY_MODULE")
            storage.retain(len(basis)*(storage.tuple_bytes(n)+n*getsizeof(q)))
            active_labels.append(label);operators.append(terms);biases.append(bias)
            bases.append(basis);orders.append(order)
        m=len(bases)
        if m<minimum_factors:return None
        parents=list(range(m))
        def root(i):
            while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
            return i
        # Cross-action on any admitted module basis vector forces a merge.
        for i,op in enumerate(operators):
            check()
            if not any(op):continue
            for j,basis in enumerate(bases):
                if root(i)==root(j):continue
                if any(any(_sparse_action(op,v,q)) for v in basis):parents[root(j)]=root(i)
        initial={}
        for i in range(m):initial.setdefault(root(i),[]).append(i)
        if len(initial)<minimum_factors:return None
        initial=tuple(tuple(g) for g in initial.values())
        group_bases=tuple(tuple(sorted({v for i in ids for v in bases[i]})) for ids in initial)
        cache={0:1};calls=hits=0
        def cardinality(mask):
            nonlocal calls,hits
            check()
            if mask in cache:hits+=1;return cache[mask]
            cols=tuple(sorted({v for i in _indices(mask) for v in group_bases[i]}))
            if mask.bit_count()==1 and len(initial[mask.bit_length()-1])==1:
                count=orders[initial[mask.bit_length()-1][0]]
            else:
                storage.fits(n*len(cols)*(storage.pointer+getsizeof(q)))
                _,d,_,_=_modular_reduce(_columns(cols,n),n,q,check,columns=len(cols))
                count=prod(q//gcd(q,x) for x in d);calls+=1
            try:storage.retain(getsizeof(mask)+getsizeof(count)+4*storage.pointer);cache[mask]=count
            except ProofStorageExceeded:pass
            return count
        allmask=(1<<len(initial))-1
        if cardinality(allmask)!=hcount:raise RuntimeError("AFFINE_ACTION_HULL_SPAN")
        partition=_finest_partition(tuple(cardinality(1<<i) for i in range(len(initial))),cardinality,check)
        if len(partition)<minimum_factors:return None
        # Each group uses a compact module chart with actual residue values.
        # Compress its bases before the global solve to avoid redundant labels.
        charts=[];components=[];hull_orders=[];local_labels=[None]*len(labels)
        sizes=[1];all_bases=[];remaining_states,remaining_elements,_=_local_limits(check)
        for mask in partition:
            check();storage.refresh()
            ids=tuple(i for j in _indices(mask) for i in initial[j])
            cols=tuple(sorted({v for i in ids for v in bases[i]}))
            _,d,u,w=_modular_reduce(_columns(cols,n),n,q,check,columns=len(cols),transform=True,basis=True)
            act=tuple((i,gcd(q,x)) for i,x in enumerate(d) if gcd(q,x)<q)
            width=len(act);order=prod(q//v for _,v in act)
            if order!=cardinality(mask):raise RuntimeError("AFFINE_ACTION_GROUP_SPAN")
            storage.fits(3*n*width*(storage.pointer+getsizeof(q)))
            decode=tuple(tuple(row[i] for i,_ in act) for row in w)
            p=tuple(tuple(u[i]) for i,_ in act)
            div=tuple(v for _,v in act)
            def encode(v):return tuple(sum(a*x for a,x in zip(row,v))%q for row in p)
            def lift(v):return tuple(sum(a*x for a,x in zip(row,v))%q for row in decode)
            gen=tuple(tuple(row[k]*div[k]%q for row in decode) for k in range(width))
            for k,v in enumerate(gen):
                check()
                if encode(v)!=tuple(div[k] if i==k else 0 for i in range(width)):
                    raise RuntimeError("AFFINE_ACTION_LOCAL_DECODER")
            base_ids=tuple(range(len(all_bases),len(all_bases)+width)) if paths else ()
            if paths:all_bases.extend(gen)
            encoded=tuple(encode(v) for v in gen) if paths else ()
            moves={}
            for i in ids:
                check()
                op=operators[i];bias=biases[i];b=encode(bias)
                if lift(b)!=bias or any(x%d for x,d in zip(b,div)):raise RuntimeError("AFFINE_ACTION_BIAS")
                # Apply to actual ideal generators and divide only to
                # obtain a valid modular representation on that ideal.
                # Instead use full arbitrary decoder columns then check
                # the equality on each ideal generator.
                cols=tuple(encode(_sparse_action(op,tuple(row[k] for row in decode),q)) for k in range(width))
                for k,v in enumerate(gen):
                    delta=tuple(x*div[k]%q for x in cols[k])
                    if lift(delta)!=_sparse_action(op,v,q) or any(x%d for x,d in zip(delta,div)):
                        raise RuntimeError("AFFINE_ACTION_LOCAL_INTERTWINING")
                move=tuple((b[j],tuple((k,(cols[k][j]+int(k==j))%q) for k in range(width)
                                       if (cols[k][j]+int(k==j))%q)) for j in range(width))
                moves.setdefault(move,active_labels[i]);local_labels[active_labels[i]]=len(components),move
            # Unknown local orbit size: bound by live state slots, not by
            # assuming the entire additive module is reachable.
            limit=min(order,remaining_states,remaining_elements//width)
            factor=_LocalAffine.compile((0,)*width,q,moves,limit,check,paths)
            if factor is None:return None
            count=sum(map(len,factor.layers));remaining_states-=count;remaining_elements-=count*width
            storage.refresh();storage.fits((len(sizes)+len(factor.layers)-1)*(storage.pointer+getsizeof(prod(hull_orders)*order)))
            sizes=_convolve_layers(sizes,factor.layer_sizes(),check)
            pos=tuple(i for i,row in enumerate(decode) if any(row))
            charts.append(_GroupChart(pos,base_ids,encoded if paths else (),tuple(decode[i] for i in pos),q,count))
            components.append(factor);hull_orders.append(order)
        domain=prod(c.count for c in charts)
        if sum(sizes)!=domain:raise RuntimeError("AFFINE_ACTION_ORBIT_COUNT")
        solves=()
        if paths:
            _,d,u,_,v=_modular_reduce(_columns(all_bases,n),n,q,check,columns=len(all_bases),
                                      transform=True,column_transform=True)
            if prod(q//gcd(q,x) for x in d)!=hcount:raise RuntimeError("AFFINE_ACTION_SOLVE_SPAN")
            solves=((tuple(range(n)),tuple(range(len(all_bases))),(),d,u,v),)
        return cls(start,tuple(components),tuple(local_labels),tuple(sizes),domain,q,tuple(charts),solves,
                   len(all_bases),(calls,hits),tuple(hull_orders))

    def window_step(self,state,move):return _apply(state,move,self.modulus)

    def window_reverse_distances(self,component,target,check):
        return self.components[component].target_distances(target,check)
