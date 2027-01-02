"""Exact labelled paths in independent cyclic generator coordinates."""
from dataclasses import dataclass
from math import gcd,lcm,prod,comb
from sys import getsizeof,int_info

from .regular_abelian_translation_layers import acquire_regular_abelian_chart
from .incoming_credit import _modular_reduce
from .additive_translation_product import _solve
from .structural_storage import ProofStorage,ProofUnavailable,optional_proof


@dataclass(frozen=True)
class RegularAbelianNearest:
    result:object
    facts:dict
    backend="analytic_regular_abelian_nearest"
    def nearest(self,targets,check):check();return self.result
    def evidence(self):return dict(self.facts)


@dataclass(frozen=True)
class RegularAbelianWindow:
    proof:object
    targets:tuple
    orders:tuple
    label_axes:tuple
    padding:tuple
    facts:dict
    exact_count:object=None
    backend="analytic_regular_abelian_window"
    @property
    def count(self):return self.exact_count
    def evidence(self):return dict(self.facts)

    def candidates(self,length,check):
        if self.proof.result is None:return
        root=(0,)*len(self.orders)
        def terminal(x):
            for i,t in self.targets:
                if t==x:return i
            return None
        def feasible(x,left):
            for _,target in self.targets:
                check()
                d=sum((b-a)%m for a,b,m in zip(x,target,self.orders))
                if d<=left and self.padding[left-d]:return True
            return False
        if length==0:
            i=terminal(root)
            if i is not None:yield (),i
            return
        if length>=len(self.padding) or not feasible(root,length):return
        def choices(x,left):
            for label,axis in enumerate(self.label_axes):
                check()
                if axis is None:y=x
                else:y=x[:axis]+((x[axis]+1)%self.orders[axis],)+x[axis+1:]
                if feasible(y,left-1):yield label,y
        stack=[choices(root,length)];word=[]
        while stack:
            check();item=next(stack[-1],None)
            if item is None:
                stack.pop()
                if word:word.pop()
                continue
            label,y=item
            if len(stack)==length:
                i=terminal(y)
                if i is None:raise RuntimeError("REGULAR_ABELIAN_WINDOW_TERMINAL")
                yield (*word,label),i
            else:
                word.append(label);stack.append(choices(y,length-len(word)))


@optional_proof
def _count_windows(targets,orders,aliases,loops,maximum,storage,domain):
    check=storage.check
    # Whole finite-state length table is a reference structural upper
    # geometry, not a predicted speed. Decline large optional work.
    limit=domain*(maximum+1);work=0;hist=[0]*(maximum+1)
    # Every exact count is bounded by the number of original labelled
    # words of its length. Charge the corresponding actual Python
    # integer digit representation before allocating count arrays.
    alphabet=sum(aliases)+loops
    bits=1+maximum*alphabet.bit_length()
    integer_bytes=getsizeof(0)+((bits+int_info.bits_per_digit-1)//int_info.bits_per_digit)*int_info.sizeof_digit
    storage.fits(3*(storage.tuple_bytes(maximum+1)+(maximum+1)*integer_bytes))
    for _,target in targets:
        counts=[1]+[0]*maximum
        for m,a,t in zip(orders,aliases,target,strict=True):
            check();child=[0]*(maximum+1)
            for n in range(t,maximum+1,m):
                weight=a**n
                for k,b in enumerate(counts[:maximum-n+1]):
                    check();work+=1
                    if work>=limit:return None
                    if b:child[n+k]+=comb(n+k,n)*weight*b
            counts=child
        if loops:
            child=[0]*(maximum+1)
            for n in range(maximum+1):
                check();weight=loops**n
                for k,b in enumerate(counts[:maximum-n+1]):
                    check();work+=1
                    if work>=limit:return None
                    if b:child[n+k]+=comb(n+k,n)*weight*b
            counts=child
        for i,v in enumerate(counts):hist[i]+=v
    return tuple(hist),work


@dataclass(frozen=True)
class RegularAbelianProjectedPath:
    chart:object
    plan:object
    projected:dict
    regular_abelian_projected_receipt:dict

    def __getattr__(self,name):return getattr(self.plan,name)

    def _targets(self,targets,check):
        for idx,physical in targets:
            check()
            local=self.projected.get((idx,tuple(physical)))
            if local is not None:yield idx,local

    def nearest(self,targets,check):
        targets=tuple(targets)
        witness=self.plan.nearest(self._targets(targets,check),check)
        if witness is None:return None
        d,i,compact,word=witness
        physical=dict(targets)[i]
        if self.projected[i,tuple(physical)]!=compact:
            raise RuntimeError("REGULAR_ABELIAN_PROJECTED_PATH_TARGET")
        return d,i,physical,word

    def path_targets(self,targets,check):
        targets=tuple(targets);physical=dict(targets)
        for d,i,compact,local in self.plan.path_targets(self._targets(targets,check),check):
            if self.projected[i,tuple(physical[i])]!=compact:
                raise RuntimeError("REGULAR_ABELIAN_PROJECTED_PATH_TARGET")
            yield d,i,physical[i],local


def _projected_paths(chart,aliases,identity_labels,eligible,storage,subgroup,acquired,orders):
    check=storage.check;r=chart.width
    label_count=sum(map(len,aliases))+len(identity_labels)
    if set(identity_labels).union(*(set(ids) for ids in aliases))!=set(range(label_count)):
        raise RuntimeError("REGULAR_ABELIAN_LABEL_PARTITION")
    # All aliases, including identity, retain their original labels.
    lowering=label_count*(r+1)**2
    direct=subgroup*label_count*len(chart.rows)
    if acquired+lowering>=direct:return None
    storage.fits(label_count*storage.pointer)
    vectors=[(0,)*r]*label_count
    for v,ids in zip(chart.vectors,aliases,strict=True):
        check()
        for i in ids:vectors[i]=v
    graph=chart.graph(vectors,storage)
    if graph is None:return None
    from .cyclic_module_translation import CyclicModuleTranslationLayers
    from .additive_translation_product import AdditiveTranslationProductLayers
    plan=CyclicModuleTranslationLayers.compile(graph,check=check)
    if plan is None:plan=AdditiveTranslationProductLayers.compile(graph,check=check,paths=True)
    if plan is None:return None
    if plan.domain!=subgroup:raise RuntimeError("REGULAR_ABELIAN_PROJECTED_COUNT")
    projected={}
    for idx,physical,local in eligible:
        check();storage.retain(storage.tuple_bytes(r+1)+r*getsizeof(chart.modulus)+5*storage.pointer)
        projected[idx,tuple(physical)]=chart.encode(local)
    facts=dict(method="regular_abelian_projected_path",modulus=chart.modulus,
               factor_digit_orders=[list(ds) for ds in chart.moduli],generator_orders=orders,
               subgroup_cardinality=subgroup,verified_local_label_cells=chart.verified,
               compact_backend=plan.backend,precompact_candidate_geometry=acquired+lowering,
               explicit_joined_map_reads=direct)
    return RegularAbelianProjectedPath(chart,plan,projected,facts)


@optional_proof
def compile_regular_abelian_factor_paths(rows,moves,labels,aliases,identity_labels,eligible,storage,*,extra=None):
    check=storage.check
    chart=acquire_regular_abelian_chart(rows,moves,storage)
    if chart is None:return None
    q=chart.modulus;r=chart.width;vectors=chart.vectors;g=len(vectors);orders=[]
    if g<2:return None
    for v in vectors:
        order=1
        for x in v:check();order=lcm(order,q//gcd(q,x))
        if order==1:return None
        orders.append(order)
    domain=prod(orders)
    ambient=min(domain,prod(map(len,rows)))
    direct=ambient*g*len(rows)
    if chart.work>=direct:return None
    storage.fits((r*g+r*r+g*g)*(storage.pointer+getsizeof(q)))
    matrix=tuple(v[i] for i in range(r) for v in vectors)
    allowance=min(direct-chart.work,r*g*(r+g))
    remaining=allowance
    def tick():
        nonlocal remaining
        check();remaining-=max(r,g)
        if remaining<=0:raise ProofUnavailable("REGULAR_ABELIAN_PATH_ELIMINATION_WORK")
    _,diag,U,_,V=_modular_reduce(matrix,r,q,tick,columns=g,transform=True,column_transform=True)
    subgroup=prod(q//gcd(q,d) for d in diag)
    acquired=chart.work+allowance-remaining
    if acquired>=subgroup*g*len(rows):return None
    if subgroup!=domain:
        return _projected_paths(chart,aliases,identity_labels,eligible,storage,subgroup,acquired,orders)
    best=None;targets=[]
    for idx,physical,local in eligible:
        check();target=chart.encode(local)[:-1];coeff=_solve(q,diag,U,V,target,check)
        if coeff is None:continue
        coeff=tuple(a%m for a,m in zip(coeff,orders,strict=True))
        if tuple(sum(a*v[i] for a,v in zip(coeff,vectors))%q for i in range(r))!=target:
            raise RuntimeError("REGULAR_ABELIAN_PATH_RECONSTRUCTION")
        distance=sum(coeff);targets.append((idx,coeff))
        if best is None or (distance,idx)<best[:2]:
            storage.fits(storage.tuple_bytes(distance))
            word=tuple(label for label,n in zip(labels,coeff,strict=True) for _ in range(n))
            best=distance,idx,physical,word
    facts=dict(regular_abelian_path_method="independent_generator_subgroups",
               regular_abelian_path_domain=domain,regular_abelian_path_modulus=q,
               regular_abelian_path_factor_orders=[list(ds) for ds in chart.moduli],
               regular_abelian_path_generator_orders=orders,
               regular_abelian_path_verified_cells=chart.verified,
               regular_abelian_path_targets=len(targets))
    proof=RegularAbelianNearest(best,facts)
    if extra is None:return proof
    if best is None:return RegularAbelianWindow(proof,(),tuple(orders),(),(),{},0)
    maximum=best[0]+extra
    from .graph_definition import I64_MAX
    if maximum>I64_MAX:return RegularAbelianWindow(proof,(),tuple(orders),(),(),{},None)
    storage.fits(2*(maximum+1)+getsizeof(bytearray())+getsizeof(b""))
    padding=bytearray(maximum+1);padding[0]=1
    periods=tuple(set(orders)|({1} if identity_labels else set()))
    for i in range(1,maximum+1):
        check();padding[i]=any(m<=i and padding[i-m] for m in periods)
    label_count=sum(map(len,aliases))+len(identity_labels)
    if set(identity_labels).union(*(set(ids) for ids in aliases))!=set(range(label_count)):
        raise RuntimeError("REGULAR_ABELIAN_LABEL_PARTITION")
    labels_by_axis=[None]*label_count
    for axis,ids in enumerate(aliases):
        for label in ids:labels_by_axis[label]=axis
    exact=None
    window_facts=dict(regular_abelian_window_padding_periods=list(sorted(periods)))
    if getattr(check,"remaining_seconds",None) is None:
        result=_count_windows(targets,orders,tuple(map(len,aliases)),len(identity_labels),
                              maximum,ProofStorage(check),domain)
        if result is not None:
            hist,work=result;exact=sum(hist[best[0]:])
            window_facts.update(commuting_window_lengths=[dict(length=d,count=hist[d])
                                for d in range(best[0],maximum+1)],
                                regular_abelian_window_count_work=work,
                                regular_abelian_window_count_status="EXACT")
        else:window_facts["regular_abelian_window_count_status"]="OPTIONAL_PROOF_DECLINED"
    else:window_facts["regular_abelian_window_count_status"]="DEFERRED_OUTPUT_DEADLINE"
    return RegularAbelianWindow(proof,tuple(targets),tuple(orders),tuple(labels_by_axis),bytes(padding),window_facts,exact)
