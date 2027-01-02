"""Replay exact compact path proofs on the original permutation labels."""
from dataclasses import dataclass
from operator import index


def _receipt(chart,backend):
    return dict(rank=chart.bits,original_elements=chart.original_width,
                native_elements=chart.graph.state_elements,translation_rank=chart.translation_rank,
                source_graph_sha256=chart.source_digest,native_graph_sha256=chart.graph.digest(),
                compact_backend=backend)


@dataclass(frozen=True)
class BinaryHullXorPath:
    chart:object
    plan:object
    backend="analytic_binary_permutation_xor"

    @property
    def binary_hull_receipt(self):return _receipt(self.chart,getattr(self.plan,"backend","analytic_xor"))
    def encode(self,state):return self.plan.encode(self.chart.encode(state))
    def __getattr__(self,name):return getattr(self.plan,name)


@dataclass(frozen=True)
class BinaryHullProductPath:
    chart:object
    plan:object
    indices:tuple

    @property
    def backend(self):return self.plan.backend
    @property
    def binary_hull_receipt(self):return _receipt(self.chart,self.plan.backend)

    def __getattr__(self,name):return getattr(self.plan,name)

    def _targets(self,targets):
        by_original={i:j for j,i in enumerate(self.indices)}
        result=[]
        for i,state in targets:
            j=by_original.get(i)
            if j is None:continue
            result.append((j,tuple(self.chart.encode(state))))
        return tuple(result)

    def nearest(self,targets,check):
        found=self.plan.nearest(self._targets(targets),check)
        if found is None:return None
        distance,index,target,word=found
        return distance,self.indices[index],tuple(self.chart.decode(target)),word

    def path_targets(self,targets,check):
        projected=self._targets(targets)
        for distance,index,target,local in self.plan.path_targets(projected,check):
            yield distance,self.indices[index],tuple(self.chart.decode(target)),local

    def evidence(self):
        callback=getattr(self.plan,"evidence",None)
        result={} if callback is None else dict(callback())
        result["binary_permutation_hull"]=self.binary_hull_receipt
        return result

    @property
    def proof(self):
        return BinaryHullProductPath(self.chart,self.plan.proof,self.indices)

    def candidates(self,length,check):
        for word,index in self.plan.candidates(length,check):
            yield word,None if index is None else self.indices[index]


def compile_binary_hull_path(chart,targets,mode,max_seconds,started,*,extra_steps,direction,
                             output_bounded=False,source_graph=None,check=None):
    """Re-enter the same exact selector on a different certified action.

    The compact graph is matrix-kind, so this call cannot recurse back
    to the permutation offer. Excluded physical targets are never sent
    as fabricated compact roots. Retain their original IDs by a map.
    """
    from .path_search import _select_analytic_path
    compact=[];indices=[];excluded=[]
    for i,target in targets:
        try:row=tuple(chart.encode(target))
        except ValueError:excluded.append(i);continue
        compact.append(row);indices.append(i)
    if not compact:
        return {"_domain_exclusion":dict(method="CERTIFIED_BINARY_PERMUTATION_HULL",
            binary_permutation_hull=_receipt(chart,"none"),excluded_target_indices=excluded)}
    priority=None
    if mode in ("nearest","window") and source_graph is not None and check is not None:
        from .binary_affine_normal_nearest import compile_binary_normal_nearest,single_shared_word_bound
        priority=single_shared_word_bound(chart,source_graph,check);group_bound=None
        if priority is None:
            from .binary_affine_order import shared_affine_group_bound
            group_bound=shared_affine_group_bound(chart,check)
            if group_bound is not None:priority=group_bound["macro_upper"]
        if priority is not None:
            if mode=="nearest":normal=compile_binary_normal_nearest(chart,targets,check)
            else:
                from .binary_affine_normal_window import compile_binary_normal_window
                normal=compile_binary_normal_window(chart,targets,index(extra_steps),check,output_bounded=output_bounded)
            if normal is not None:
                normal.facts["normal_form_shared_macro_upper"]=priority
                if group_bound is not None:normal.facts["normal_form_shared_group"]=group_bound
                normal.facts["binary_permutation_hull"]=_receipt(chart,normal.backend)
                return {"_analytic_product":normal}
    _,options,_=_select_analytic_path(chart.graph,mode,max_seconds,started,tune="auto",native_requested=False,
                                    target_count=len(compact),targets=compact,extra_steps=extra_steps,
                                    session=None,direction=direction,output_bounded=output_bounded)
    if "_analytic_xor" in options:
        return {"_analytic_xor":BinaryHullXorPath(chart,options["_analytic_xor"])}
    if "_analytic_product" in options:
        return {"_analytic_product":BinaryHullProductPath(chart,options["_analytic_product"],tuple(indices))}
    if "_domain_exclusion" in options:
        return {"_domain_exclusion":dict(method="CERTIFIED_BINARY_PERMUTATION_HULL_COMPACT_EXCLUSION",
            compact_exclusion=options["_domain_exclusion"],binary_permutation_hull=_receipt(chart,"none"),
            excluded_target_indices=excluded)}
    if options.get("_selection_timed_out"):return options
    if mode in ("nearest","window") and source_graph is not None and check is not None and priority is None:
        if mode=="nearest":normal=compile_binary_normal_nearest(chart,targets,check)
        else:
            from .binary_affine_normal_window import compile_binary_normal_window
            normal=compile_binary_normal_window(chart,targets,index(extra_steps),check,output_bounded=output_bounded)
        if normal is not None:
            normal.facts["binary_permutation_hull"]=_receipt(chart,normal.backend)
            return {"_analytic_product":normal}
    return None
