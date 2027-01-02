"""Lossless original-column selection over arbitrary uniform residue rings.

Use an exact module membership oracle instead of assuming a unit pivot.
Only the selected-column reduction needs right transformations, never
the potentially enormous complete column catalogue.
"""
from dataclasses import dataclass
from sys import getsizeof
from math import gcd

from .additive_translation_product import _solve
from .affine_coordinates import _Budget
from .future_image_credit import ModuleBasis
from .incoming_credit import _modular_reduce
from .incoming_image_credit import _uniform_ring
from .root_module_coordinates import _certify_columns
from .structural_storage import ProofStorage,ProofProgress,ProofStorageExceeded,optional_proof


@optional_proof
def compile_residue_column_chart(graph,check):
    if graph.action_kind!="matrix":return None
    action=graph._data["action"];n,c=action["rows"],action["cols"]
    if c<2:return None
    q=_uniform_ring(graph)
    if q is None or not action["generators"][0]["modulo"]:return None
    start=tuple(graph.start)
    if any(not 0<=x<q for x in start):return None
    storage=ProofStorage(check);selected=[];vectors=[];module=None
    zero=(0,)*n
    # Only exact membership skips a nonzero column. A new admitted
    # column strictly increases module cardinality, regardless of torsion.
    # Descending exact cyclic order avoids choosing a proper-power
    # column before an available generator of its entire subgroup.
    # This is a constructive spanning heuristic, not a minimality claim.
    storage.fits(c*(2*storage.pointer+2*getsizeof(c)))
    priorities=[]
    for j in range(c):
        check();priorities.append((gcd(q,*start[j::c]),j))
    priorities.sort()
    progress=ProofProgress(check)
    for step,(_,j) in enumerate(priorities):
        check();v=start[j::c]
        if v!=zero and (module is None or not module.image.contains(v,1,check)):
            storage.fits((n*len(vectors)+3*n*n+n)*(storage.pointer+getsizeof(q)))
            old=1 if module is None else module.image.cardinality
            vectors.append(v);selected.append(j)
            if module is None:
                values=v;cols=1
            else:
                cols=module.columns+1
                values=tuple(x for i in range(n) for x in
                             (*module.values[i*module.columns:(i+1)*module.columns],v[i]))
            module=ModuleBasis.compile(values,n,cols,q,check)
            if module.image.cardinality<=old:raise RuntimeError("RESIDUE_COLUMN_MODULE_GROWTH")
            if module.image.cardinality==q**n:break
        progress.advance(1,c-step-1)
    k=len(selected)
    if not 0<k<c:return None
    # Every selected column stays literally selected; other coefficient
    # vectors are an arbitrary exact modular solve. Nonunique solutions
    # are harmless, because the original reconstruction is verified.
    values=tuple(v[i] for i in range(n) for v in vectors)
    _,d,u,_,v=_modular_reduce(values,n,q,check,columns=k,transform=True,column_transform=True)
    storage.refresh();storage.fits((k*c+n*c)*(storage.pointer+getsizeof(q)))
    coefficients=[[] for _ in selected];slots={j:i for i,j in enumerate(selected)};cache={}
    progress=ProofProgress(check)
    for j in range(c):
        check();physical=start[j::c]
        if j in slots:col=tuple(int(i==slots[j]) for i in range(k))
        else:
            col=cache.get(physical)
            if col is None:
                col=_solve(q,d,u,v,physical,check)
                if col is None:raise RuntimeError("RESIDUE_COLUMN_MISSING_COEFFICIENT")
        if physical not in cache:
            try:storage.retain(getsizeof(physical)+getsizeof(col)+4*storage.pointer);cache[physical]=col
            except ProofStorageExceeded:pass
        for i,x in enumerate(col):coefficients[i].append(x)
        progress.advance(1,c-j-1)
    return _certify_columns(graph,tuple(selected),tuple(x for row in coefficients for x in row),
                            (0,)*(n*c),_Budget(None,None,check))


@dataclass(frozen=True)
class ResidueColumnProduct:
    plan:object
    chart:object

    @property
    def start(self):return tuple(self.chart.expand(self.plan.start))

    @property
    def column_reduction(self):
        return dict(original_columns=self.chart.columns,selected_columns=list(self.chart.selected),
                    original_elements=self.chart.rows*self.chart.columns,
                    reduced_elements=self.chart.graph.state_elements)

    def __getattr__(self,name):return getattr(self.plan,name)

    def iter_layer_states(self,depth):
        for state in self.plan.iter_layer_states(depth):yield tuple(self.chart.expand(state))

    def _targets(self,targets,check):
        for index,state in targets:
            check()
            try:local=tuple(self.chart.project(state))
            except ValueError:continue
            yield index,local

    def nearest(self,targets,check):
        witness=self.plan.nearest(self._targets(targets,check),check)
        if witness is None:return None
        distance,index,state,word=witness
        return distance,index,tuple(self.chart.expand(state)),word

    def path_targets(self,targets,check):
        for distance,index,state,local in self.plan.path_targets(self._targets(targets,check),check):
            yield distance,index,tuple(self.chart.expand(state)),local
