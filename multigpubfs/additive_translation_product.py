"""Finest exact direct-sum partition of finite additive translation labels.

Dependence is a cardinality predicate on subgroups, not on their physical
coordinate supports. Every merge of a minimal dependent set is forced in
any direct-sum partition. Local distances remain exact directed distances.
"""
from dataclasses import dataclass
from math import gcd,prod
from sys import getsizeof

from .incoming_credit import _modular_reduce
from .cyclic_module_translation import _cyclic_order,_coefficient
from .structural_storage import ProofStorage,ProofStorageExceeded,optional_proof
from .workload_geometry import (_IndependentProductLayers,_EnumeratedTranslationFactor,
    _local_limits,_convolve_layers,_matrix_translation_certificate,_rows,_add_modular_shift)


def _minimal_conflict(groups, dependent, check):
    """QuickXplain: B+C infeasible; return minimal C' with B+C' infeasible."""
    def visit(background,candidates):
        check()
        if not candidates or dependent(background):return ()
        if len(candidates)==1:return candidates
        mid=len(candidates)//2
        a,b=candidates[:mid],candidates[mid:]
        d2=visit(background+a,b)
        d1=visit(background+d2,a)
        return d1+d2
    if not dependent(groups):return ()
    return visit((),groups)


def _finest_partition(orders,cardinality,check):
    """The cardinality oracle accepts a bitmask of original subgroups."""
    groups=tuple(1<<i for i in range(len(orders)))
    total=cardinality((1<<len(orders))-1)
    if prod(orders)==total:return groups
    def dependent(candidates):
        if len(candidates)<2:return False
        union=0;upper=1
        for mask in candidates:
            check();union|=mask;upper*=cardinality(mask)
        actual=cardinality(union)
        if actual>upper:raise RuntimeError("ADDITIVE_CARDINALITY_ORACLE")
        return actual<upper
    while dependent(groups):
        conflict=_minimal_conflict(groups,dependent,check)
        if len(conflict)<2:raise RuntimeError("ADDITIVE_CONFLICT_CERTIFICATE")
        merged=0
        for mask in conflict:merged|=mask
        groups=tuple(mask for mask in groups if mask not in conflict)+(merged,)
    if prod(cardinality(mask) for mask in groups)!=total:raise RuntimeError("ADDITIVE_DIRECT_SUM")
    return groups


def _indices(mask):
    while mask:
        bit=mask&-mask;mask^=bit
        yield bit.bit_length()-1


def _solve(q,diagonal,left,right,delta,check):
    transformed=[]
    for row in left:
        check();transformed.append(sum(a*x for a,x in zip(row,delta))%q)
    t=[0]*len(right)
    for i,(d,y) in enumerate(zip(diagonal,transformed)):
        check();g=gcd(q,d)
        if y%g:return None
        if i<len(t) and q//g>1:t[i]=(y//g)*pow(d//g,-1,q//g)%(q//g)
    return tuple(sum(a*x for a,x in zip(row,t))%q for row in right)


@dataclass(frozen=True)
class _TranslatedLookup:
    distances:dict
    target:tuple
    modulus:int

    def get(self,state):
        if len(state)!=len(self.target):return None
        delta=tuple((a-b)%self.modulus for a,b in zip(self.target,state))
        return self.distances.get(delta)

    def __getitem__(self,state):
        value=self.get(state)
        if value is None:raise RuntimeError("ADDITIVE_REVERSE_DOMAIN")
        return value


@dataclass(frozen=True)
class _UnitLookup:
    modulus:int
    target:int|None=None
    def get(self,state):
        if len(state)!=1 or not 0<=state[0]<self.modulus:return None
        return state[0] if self.target is None else (self.target-state[0])%self.modulus
    def __getitem__(self,state):
        value=self.get(state)
        if value is None:raise RuntimeError("ADDITIVE_UNIT_DOMAIN")
        return value


@dataclass(frozen=True)
class _UnitCycle:
    """One actual unit step (possibly aliases): no local state/parent table."""
    modulus:int
    label:int
    sizes:tuple
    positions=(0,)
    seed=(0,)
    parents=()
    def layer_sizes(self):return self.sizes
    def iter_layer_states(self,depth):return iter(((depth,),))
    def start_distances(self,check):return _UnitLookup(self.modulus)
    def target_distances(self,target,check):
        check();return _UnitLookup(self.modulus,target[0]),self.modulus
    def shortest_word(self,state,lookup,check):
        for _ in range(state[0]):check();yield self.label


@dataclass(frozen=True)
class _GroupChart:
    physical:tuple
    base_ids:tuple
    encoded_bases:tuple
    decode_rows:tuple
    modulus:int
    count:int


@dataclass(frozen=True)
class AdditiveTranslationProductLayers(_IndependentProductLayers):
    backend="analytic_additive_translation_product"

    modulus:int
    charts:tuple
    solve_blocks:tuple
    base_count:int
    proof_work:tuple

    @classmethod
    @optional_proof
    def compile(cls,graph,*,check=None,_phase_memo=None,paths=True):
        if graph.action_kind!="matrix":return None
        check=check or (lambda:None)
        q=graph._data["action"]["generators"][0]["modulo"];start=tuple(graph.start)
        phases=_matrix_translation_certificate(start,graph._data["action"],check,_phase_memo)
        if phases is None:return None
        cycles,labels=phases;positions=tuple(p[0] for p,_ in cycles)
        if not positions:return None
        strides=tuple(v.stride for _,v in cycles);storage=ProofStorage(check)
        unique={}
        for g,row in enumerate(labels):
            check()
            storage.fits(storage.tuple_bytes(len(positions))+len(positions)*getsizeof(q))
            v=tuple(a*b%q for a,b in zip(row,strides))
            if not any(v):continue
            if v not in unique:
                storage.retain(storage.tuple_bytes(len(v))+len(v)*getsizeof(q)+storage.pointer)
                unique[v]=[]
            unique[v].append(g);storage.retain(storage.pointer)
        # Containment is itself a forced merge. Avoid paying modular
        # reductions for identical/proper-power labels.
        bases=[];orders=[];supports=[];label_groups=[]
        storage.fits(len(unique)*(storage.tuple_bytes(4)+getsizeof(q)))
        ordered=sorted(((_cyclic_order(v,q,check),v,aliases,
                         sum(1<<i for i,x in enumerate(v) if x))
                        for v,aliases in unique.items()),key=lambda t:-t[0])
        for order,v,aliases,support in ordered:
            check();found=None
            for j,(base,period,mask) in enumerate(zip(bases,orders,supports)):
                if period%order or support&~mask:continue
                if _coefficient(base,v,q,check) is not None:
                    found=j;break
            if found is None:
                found=len(bases);bases.append(v);orders.append(order)
                supports.append(support);label_groups.append([])
            label_groups[found].append((v,tuple(aliases)))
        if len(bases)<2:return None
        # Disjoint *physical* support is already a proof of independence,
        # not a restriction on how overlapping subgroups can split.
        parents=list(range(len(bases)));owner={}
        def root(i):
            while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
            return i
        for i,support in enumerate(supports):
            check()
            for j in _indices(support):
                if j in owner:parents[root(i)]=root(owner[j])
                else:owner[j]=i
        blocks={}
        for i in range(len(bases)):blocks.setdefault(root(i),[]).append(i)
        coord={}
        for j,i in owner.items():coord.setdefault(root(i),[]).append(j)
        charts=[];solve_blocks=[];all_groups=[];block_specs=[];calls=hits=0
        for block,base_ids in blocks.items():
            check();storage.refresh()
            base_ids=tuple(base_ids);local=tuple(sorted(coord[block]));physical=tuple(positions[j] for j in local)
            local_orders=tuple(orders[i] for i in base_ids)
            cache={0:1,**{1<<i:o for i,o in enumerate(local_orders)}}
            def cardinality(mask):
                nonlocal calls,hits
                check()
                if mask in cache:hits+=1;return cache[mask]
                ids=tuple(base_ids[i] for i in _indices(mask))
                support=0
                for i in ids:support|=supports[i]
                pos=tuple(_indices(support));n,c=len(pos),len(ids)
                storage.fits(n*c*(storage.pointer+getsizeof(q)))
                matrix=tuple(bases[i][j] for j in pos for i in ids)
                _,d,_,_=_modular_reduce(matrix,n,q,check,columns=c)
                result=prod(q//gcd(q,x) for x in d);calls+=1
                try:storage.retain(storage.pointer*4+getsizeof(mask)+getsizeof(result));cache[mask]=result
                except ProofStorageExceeded:pass # future recomputation is exact
                return result
            groups=_finest_partition(local_orders,cardinality,check)
            if paths:
                block_specs.append((physical,local,base_ids,cardinality((1<<len(base_ids))-1)))
            for mask in groups:
                ids=tuple(base_ids[i] for i in _indices(mask))
                all_groups.append((ids,cardinality(mask)))
            del cache
        if len(all_groups)<2:return None
        # All-cyclic success belongs to the less costly prior solver.
        if all(len(ids)==1 for ids,_ in all_groups):return None
        # Do not acquire target maps for a partition that cannot improve
        # the whole traversal or for counts/archives that never encode a target.
        for physical,local,base_ids,expected in block_specs:
            check()
            if len(base_ids)==1:
                solve_blocks.append((physical,base_ids,tuple(bases[base_ids[0]][j] for j in local),(),(),()))
            else:
                n,c=len(local),len(base_ids)
                storage.fits(n*c*(storage.pointer+getsizeof(q)))
                matrix=tuple(bases[i][j] for j in local for i in base_ids)
                _,diagonal,left,_,right=_modular_reduce(matrix,n,q,check,columns=c,
                    transform=True,column_transform=True)
                if prod(q//gcd(q,x) for x in diagonal)!=expected:
                    raise RuntimeError("ADDITIVE_SOLVE_IMAGE")
                storage.retain((n*n+c*c+n)*(storage.pointer+getsizeof(q)))
                solve_blocks.append((physical,base_ids,(),diagonal,left,right))
        del unique,ordered,block_specs,parents,owner,blocks,coord
        storage.refresh()
        remaining_states,remaining_elements,remaining_coefficients=_local_limits(check)
        components=[];moves=[None]*graph.generator_count;sizes=[1];partial_domain=1
        for ids,count in all_groups:
            check();storage.refresh()
            support=0
            for i in ids:support|=supports[i]
            local=tuple(_indices(support));physical=tuple(positions[j] for j in local)
            if len(ids)==1:
                i=ids[0];period=orders[i];width=1
                encoded=((1,),)
                decoder=tuple((bases[i][j],) for j in local)
                def shift(v):
                    t=_coefficient(bases[i],v,q,check)
                    if t is None:raise RuntimeError("ADDITIVE_LOCAL_CONTAINMENT")
                    return (t,)
            else:
                n,c=len(local),len(ids)
                storage.fits(n*c*(storage.pointer+getsizeof(q)))
                matrix=tuple(bases[i][j] for j in local for i in ids)
                _,d,u,w=_modular_reduce(matrix,n,q,check,columns=c,transform=True,basis=True)
                active=tuple(i for i,x in enumerate(d) if q//gcd(q,x)>1)
                if prod(q//gcd(q,x) for x in d)!=count:raise RuntimeError("ADDITIVE_LOCAL_IMAGE")
                period=q;width=len(active)
                decoder=tuple(tuple(row[k] for k in active) for row in w)
                def shift(v):
                    return tuple(sum(u[k][j]*v[pos] for j,pos in enumerate(local))%q for k in active)
                encoded=tuple(shift(bases[i]) for i in ids)
            if not width:return None
            local_moves={};component=len(components)
            base_values={bases[i]:value for i,value in zip(ids,encoded)}
            for i in ids:
                for v,aliases in label_groups[i]:
                    check();value=base_values.get(v)
                    if value is None:value=shift(v)
                    if not any(value):raise RuntimeError("ADDITIVE_LOCAL_NONZERO")
                    # Independently verify every distinct physical label
                    # against the acquired decoder before local traversal.
                    if any(sum(a*b for a,b in zip(row,value))%q!=v[j]
                           for j,row in zip(local,decoder)):
                        raise RuntimeError("ADDITIVE_LOCAL_LABEL_INTERTWINING")
                    local_moves.setdefault(value,aliases[0])
                    for label in aliases:moves[label]=component,(value,period)
            if len(ids)==1 and set(local_moves)=={(1,)}:
                # Full layer vector is still required, but not one state,
                # hash entry and parent per local ordinal.
                if count!=period:raise RuntimeError("ADDITIVE_UNIT_COUNT")
                storage.fits(storage.tuple_bytes(count))
                factor=_UnitCycle(period,local_moves[(1,)],(1,)*count)
            else:
                if count>remaining_states or count*width>remaining_elements:return None
                # Enumerate only the exact known local subgroup, never
                # the Cartesian product.
                storage.fits(count*storage.tuple_bytes(width))
                factor=_EnumeratedTranslationFactor.compile(tuple(range(width)),(0,)*width,
                            period,tuple(local_moves.items()),count,check,known_count=count,keep_paths=paths)
                if factor is None:return None
                if len(factor.distances)!=count:raise RuntimeError("ADDITIVE_LOCAL_COUNT")
                remaining_states-=count;remaining_elements-=count*width
            counts=factor.layer_sizes();width_out=len(sizes)+len(counts)-1
            remaining_coefficients-=(width_out if isinstance(factor,_UnitCycle) else len(sizes)*len(counts))
            if remaining_coefficients<0:return None
            partial_domain*=count
            storage.refresh()
            storage.fits(width_out*(storage.pointer+getsizeof(partial_domain)))
            sizes=_convolve_layers(sizes,counts,check)
            components.append(factor);charts.append(_GroupChart(physical,ids,encoded if paths else (),decoder,period,count))
        domain=prod(c.count for c in charts)
        if sum(sizes)!=domain:raise RuntimeError("ADDITIVE_FINAL_COUNT")
        return cls(start,tuple(components),tuple(moves),tuple(sizes),domain,q,tuple(charts),
                   tuple(solve_blocks),len(bases),(calls,hits))

    def _decompose(self,target,check):
        q=self.modulus
        if not self.solve_blocks:raise RuntimeError("ADDITIVE_TARGET_CHART_NOT_ACQUIRED")
        if len(target)!=len(self.start) or any(not 0<=x<q for x in target):return None
        coefficients=[0]*self.base_count
        for pos,ids,base,diagonal,left,right in self.solve_blocks:
            check();delta=tuple((target[i]-self.start[i])%q for i in pos)
            if base:
                v=_coefficient(base,delta,q,check)
                if v is None:return None
                coefficients[ids[0]]=v
            else:
                z=_solve(q,diagonal,left,right,delta,check)
                if z is None:return None
                for i,v in zip(ids,z):coefficients[i]=v
        local=tuple(tuple(sum(coefficients[i]*col[j] for i,col in zip(c.base_ids,c.encoded_bases))%c.modulus
                    for j in range(len(c.encoded_bases[0]))) for c in self.charts)
        if self._lift(local,check)!=tuple(target):return None
        return local

    def _lift(self,local,check):
        out=list(self.start);q=self.modulus
        for chart,values in zip(self.charts,local):
            check()
            for i,row in zip(chart.physical,chart.decode_rows):
                out[i]=(out[i]+sum(a*b for a,b in zip(row,values)))%q
        return tuple(out)

    def _path_targets(self,targets,depths,check):
        for i,target in targets:
            check();local=self._decompose(target,check)
            if local is None:continue
            distances=tuple(table.get(value) for table,value in zip(depths,local))
            if None not in distances:yield sum(distances),i,target,local

    def window_step(self,state,move):
        shift,modulus=move
        return _add_modular_shift(state,shift,modulus)

    def window_reverse_distances(self,component,target,check):
        check();factor=self.components[component]
        if isinstance(factor,_UnitCycle):return factor.target_distances(target,check)
        if target not in factor.distances:raise RuntimeError("ADDITIVE_REVERSE_TARGET")
        return _TranslatedLookup(factor.distances,target,factor.modulus),factor.period

    def iter_layer_states(self,depth):
        if not 0<=depth<len(self.sizes):return
        depths=tuple(len(f.layer_sizes())-1 for f in self.components)
        suffix=[0]*(len(depths)+1)
        for i in reversed(range(len(depths))):suffix[i]=suffix[i+1]+depths[i]
        physical=list(self.start);q=self.modulus
        def visit(i,remaining):
            if i==len(depths):yield tuple(physical);return
            chart=self.charts[i]
            for d in range(max(0,remaining-suffix[i+1]),min(remaining,depths[i])+1):
                for state in self.components[i].iter_layer_states(d):
                    change=tuple(sum(a*b for a,b in zip(row,state))%q for row in chart.decode_rows)
                    for pos,x in zip(chart.physical,change):physical[pos]=(physical[pos]+x)%q
                    yield visit(i+1,remaining-d)
                    for pos,x in zip(chart.physical,change):physical[pos]=(physical[pos]-x)%q
        yield from _rows(visit(0,depth))
