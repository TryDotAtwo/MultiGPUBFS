"""Exact directed word metric on finite additive subgroups."""
from dataclasses import dataclass
from collections import deque
from math import gcd,prod
from sys import getsizeof
from time import perf_counter

from .incoming_credit import _modular_reduce
from .additive_translation_product import _solve
from .cyclic_module_translation import _cyclic_order
from .graph_definition import GraphDefinition
from .structural_storage import ProofStorage,ProofProgress,optional_proof
from .modular_affine_chart import add,sub


@dataclass(frozen=True)
class _IndependentMetric:
    q:int
    vectors:tuple
    orders:tuple
    diag:tuple
    U:tuple
    V:tuple
    backend="direct_independent_cyclic"

    def query(self,target,check):
        y=_solve(self.q,self.diag,self.U,self.V,target,check)
        if y is None:return None
        y=tuple(a%m for a,m in zip(y,self.orders))
        if tuple(sum(a*v[i] for a,v in zip(y,self.vectors))%self.q for i in range(len(target)))!=target:
            return None
        return sum(y),y

    def word(self,local,check):
        for label,n in enumerate(local):
            for _ in range(n):check();yield label


@dataclass(frozen=True)
class _ProductMetric:
    plan:object
    backend="existing_additive_product"

    def query(self,target,check):
        state=tuple(target)+(1,)
        found=next(iter(self.plan.path_targets([(0,state)],check)),None)
        return None if found is None else (found[0],state)

    def word(self,local,check):
        found=self.plan.nearest([(0,local)],check)
        if found is None:raise RuntimeError("MODULAR_METRIC_WITNESS")
        yield from found[3]


@dataclass(frozen=True)
class _TableMetric:
    q:int
    vectors:tuple
    distances:dict
    backend="admitted_additive_subgroup"

    def query(self,target,check):
        d=self.distances.get(target)
        return None if d is None else (d,target)

    def word(self,target,check):
        q=self.q;distance=self.distances[target];reverse=[]
        while distance:
            check()
            for label,v in enumerate(self.vectors):
                p=sub(target,v,q)
                if self.distances.get(p)==distance-1:
                    reverse.append(label);target=p;distance-=1;break
            else:raise RuntimeError("MODULAR_METRIC_PARENT")
        yield from reversed(reverse)


@optional_proof
def compile_modular_translation_metric(vectors,q,check):
    if not vectors or not any(any(v) for v in vectors):return None
    # Callers provide a unique sorted vector union. Zero aliases are
    # irrelevant for nearest distance, but preserve their label index.
    r=len(vectors[0]);storage=ProofStorage(check);check=storage.check
    n=len(vectors);storage.fits(r*n*(storage.pointer+getsizeof(q)))
    matrix=tuple(vectors[j][i] for i in range(r) for j in range(n))
    _,diag,U,_,V=_modular_reduce(matrix,r,q,check,columns=n,transform=True,column_transform=True)
    size=prod(q//gcd(q,d) for d in diag)
    orders=tuple(_cyclic_order(v,q,check) for v in vectors)
    if prod(orders)==size:return _IndependentMetric(q,vectors,orders,diag,U,V)

    product=_compile_product_metric(vectors,q,check)
    if product is not None:return product
    check()
    # A finite connected subgroup is still a valid optional metric
    # when its exact cardinality fits the actual local memory budget.
    storage.refresh();storage.fits(size*(storage.tuple_bytes(r)+r*getsizeof(q)+5*storage.pointer))
    zero=(0,)*r;dist={zero:0};pending=deque([zero]);progress=ProofProgress(check)
    while pending:
        check();x=pending.popleft();d=dist[x]
        for v in vectors:
            y=add(x,v,q)
            if y not in dist:
                storage.retain(storage.tuple_bytes(r)+r*getsizeof(q)+5*storage.pointer)
                dist[y]=d+1;pending.append(y)
        progress.advance(len(vectors),(size-len(dist)+len(pending))*len(vectors))
    if len(dist)!=size:raise RuntimeError("MODULAR_METRIC_CARDINALITY")
    return _TableMetric(q,vectors,dist)


@optional_proof
def _compile_product_metric(vectors,q,check):
    # Reuse exact pure-translation paths. Failure of the extra dense
    # graph construction does not exclude the admitted subgroup table.
    r=len(vectors[0]);n=len(vectors);storage=ProofStorage(check);check=storage.check
    # Reuse the existing exact pure-translation product catalogue,
    # including cyclic and dependent additive subgroup factorizations.
    from .path_search import analytic_path_options
    flat=[]
    storage.fits(n*(r+1)**2*(storage.pointer+getsizeof(q)))
    for v in vectors:
        check();A=[]
        for i,b in enumerate(v):A.extend([int(i==j) for j in range(r)]+[b])
        A.extend([0]*r+[1]);flat.append((A,q))
    graph=GraphDefinition.matrix(r+1,1,flat,[0]*r+[1])
    remaining=getattr(check,"remaining_seconds",None)
    end=None if remaining is None else perf_counter()+max(0.,remaining())
    options=analytic_path_options(graph,"nearest",deadline=end,target_count=1)
    plan=options.get("_analytic_product")
    if plan is not None:return _ProductMetric(plan)
    if options.get("_selection_timed_out"):return None
