"""Exact target-constrained paths through certified commutation separators.

Only nearest (one shortest labelled witness) is provided. A reordered
component word does not preserve the multiplicity of window paths.
"""
from dataclasses import dataclass
from math import prod
from sys import getsizeof

from .commuting_layers import alias_independence,ClassCommutation
from .commuting_profiles import _choices, _commuting_components, _separator_order, _word_choices
from .structural_storage import ProofStorage, ProofProgress, ProofUnavailable, optional_proof


@dataclass(frozen=True)
class CommutingNearest:
    witness: object
    facts: dict
    backend = "analytic_commuting_separator_path"

    def nearest(self,targets,check):
        check()
        if self.witness is not None:
            _,idx,target,_=self.witness
            if (idx,target) not in targets:
                raise RuntimeError("COMMUTING_NEAREST_TARGET_MISMATCH")
        return self.witness

    def evidence(self):
        return dict(self.facts)


class CommutingSplitNearest(CommutingNearest):
    backend="analytic_commuting_split_path"


class QuotientNearest(CommutingNearest):
    backend="analytic_component_quotient_path"


class SymbolicNearest(CommutingNearest):
    backend="analytic_symbolic_product_path"


class StabilizerNearest(CommutingNearest):
    backend="analytic_reversible_tuple_stabilizer_path"


class RectangularNearest(CommutingNearest):
    backend="analytic_rectangular_reverse_path"


def _matrix_factors(graph,storage,allow_dense_shared=False):
    from .matrix_coupled_layers import _partition,_local_maps
    data=_partition(graph,storage,allow_dense_shared=allow_dense_shared)
    if data is None:return None
    seed,cols,fixed,blocks,matrices=data
    result=[]
    for block in blocks:
        storage.check()
        positions,rows,maps=_local_maps(seed,cols,fixed,block,matrices,storage)
        if len(rows)>1:result.append((positions,rows,maps))
    return result


def _permutation_factors(graph,storage,allow_dense_shared=False):
    from .permutation_coordinates import position_components
    from .coupled_layers import _factor
    seed=tuple(graph.start)
    moves=graph._data["action"]["generators"]
    blocks=tuple(b for b in position_components(len(seed),moves,check=storage.check)
                 if any(seed[i]!=seed[b[0]] for i in b))
    if len(blocks)<2:return None
    catalogues=[]
    changed=[0]*len(moves)
    nonidentity=[False]*len(moves)
    for block in blocks:
        storage.check()
        local={p:i for i,p in enumerate(block)}
        root=tuple(seed[i] for i in block)
        programs=tuple(tuple(local[m[i]] for i in block) for m in moves)
        identity=tuple(range(len(block)))
        for g,p in enumerate(programs):
            storage.check()
            nonidentity[g] |= p!=identity
            changed[g] += tuple(root[i] for i in p)!=root
        storage.retain(getsizeof(programs)+sum(map(getsizeof,programs))+getsizeof(root)+3*storage.pointer)
        catalogues.append((block,root,programs))
    if not allow_dense_shared and all(not active or count==len(blocks) for active,count in zip(nonidentity,changed)):
        # Every effective label touches every factor, so no proper
        # component can finalize any output before the last one.
        return None
    result=[]
    for block,root,programs in catalogues:
        storage.check()
        unique=tuple(dict.fromkeys(programs))
        index={p:i for i,p in enumerate(unique)}
        rows,_,maps=_factor(root,[],list(unique),storage)
        if len(rows)>1:
            result.append((block,rows,tuple(maps[index[p]] for p in programs)))
    return result


def _catalogues(rows,moves,schedule,storage):
    catalogues=[]
    component_work=representatives=0
    for group,support,before,after,finished in schedule:
        storage.check()
        projected=tuple(tuple(moves[g][f] for f in support) for g in group)
        if len(group)==1:
            _,period=_choices(projected[0],(),(0,)*len(support),storage)
            costs=range(period)
            parents=None
        else:
            _,costs,parents,work=_word_choices(projected,(),storage)
            component_work+=work
        representatives+=len(costs)
        catalogues.append((group,support,before,after,finished,projected,costs,parents))
        storage.refresh()
    return catalogues,representatives,component_work


def _word(catalogue,rep,labels,check):
    group,*_,parents=catalogue
    if parents is None:
        check()
        return (labels[group[0]],)*rep
    reverse=[]
    while rep:
        check()
        rep,g=parents[rep]
        reverse.append(labels[group[g]])
    return tuple(reversed(reverse))


class _TargetNode:
    __slots__=("children","minimum","leaf")
    def __init__(self):
        self.children={}
        self.minimum=None
        self.leaf=None


def _target_trie(catalogues,eligible,storage):
    root=_TargetNode()
    nodes=1
    for idx,target,codes in eligible:
        storage.check()
        node=root
        node.minimum=idx if node.minimum is None else min(node.minimum,idx)
        for catalogue in catalogues:
            storage.check()
            final=tuple(codes[f] for f in catalogue[4])
            child=node.children.get(final)
            if child is None:
                child=_TargetNode()
                storage.retain(getsizeof(child)+getsizeof(final)+getsizeof(child.children)+3*storage.pointer)
                node.children[final]=child
                nodes+=1
            node=child
            node.minimum=idx if node.minimum is None else min(node.minimum,idx)
        if node.leaf is None or idx<node.leaf[0]:
            node.leaf=idx,target
    return root,nodes


def _target_stage(catalogue,costs,node,storage,best):
    """Apply all representatives once for the actual requested children."""
    group,support,before,after,finished,moves,weights,parents=catalogue
    check=storage.check
    previous_index={f:i for i,f in enumerate(before)}
    current_index={f:i for i,f in enumerate(support)}
    replay={}
    def chain(s):
        projected=tuple(s[previous_index[f]] if f in previous_index else 0 for f in support)
        if projected in replay:
            return replay[projected]
        result=[projected]
        for i in range(1,len(weights)):
            check()
            if parents is None:
                prior,move=result[-1],moves[0]
            else:
                parent,g=parents[i]
                prior,move=result[parent],moves[g]
            child=tuple(m[v] for m,v in zip(move,prior))
            storage.retain(getsizeof(child)+storage.pointer)
            result.append(child)
        storage.retain(getsizeof(result)+getsizeof(projected)+storage.pointer)
        replay[projected]=result
        return result
    children={}
    transitions=0
    progress=ProofProgress(check)
    pending=len(costs)*len(weights)
    for state,d in costs.items():
        for rep,child in enumerate(chain(state)):
            check()
            transitions+=1
            wanted=tuple(child[current_index[f]] for f in finished)
            next_node=node.children.get(wanted)
            if next_node is None:
                continue
            cost=d+weights[rep]
            # All remaining edge costs are nonnegative. The earliest
            # ID under a prefix bounds tie eligibility even if DFS has
            # visited a different, later-index prefix first.
            if best is not None and (cost,next_node.minimum)>=(best[0],best[1]):
                continue
            if next_node not in children:
                storage.retain(2*getsizeof({})+storage.tuple_bytes(2)+storage.pointer)
                children[next_node]=({}, {})
            following,back=children[next_node]
            live=tuple(child[current_index[f]] if f in current_index
                       else state[previous_index[f]] for f in after)
            prior=following.get(live)
            if prior is None or cost<prior:
                if prior is None:
                    storage.retain(getsizeof(live)+getsizeof(cost)+4*storage.pointer
                                   +storage.tuple_bytes(2))
                following[live]=cost
                back[live]=(state,rep)
        pending-=len(weights)
        progress.advance(len(weights),pending)
    # Stable earliest-target priority is not an optimality assumption;
    # the strict bound and final comparison use actual distances and IDs.
    order=sorted(children,key=lambda child:child.minimum)
    def consume():
        for child in order:
            following,back=children.pop(child)
            yield child,following,back
    peak=max((len(costs) for costs,_ in children.values()),default=0)
    return consume(),transitions,peak


def _target_trie_path(catalogues,eligible,labels,storage):
    check=storage.check
    root,nodes=_target_trie(catalogues,eligible,storage)
    best=None
    expansions=0
    transitions=0
    peak=1
    def expand(stage,costs,node):
        nonlocal transitions,peak,expansions
        it,work,width=_target_stage(catalogues[stage],costs,node,storage,best)
        transitions+=work
        peak=max(peak,width)
        expansions+=1
        return it
    stack=[expand(0,{():0},root)]
    links=[]
    while stack:
        check()
        depth=len(stack)-1
        item=next(stack[-1],None)
        if item is None:
            stack.pop()
            if links:links.pop()
            storage.refresh()
            continue
        child,costs,back=item
        if depth==len(catalogues)-1:
            if set(costs)!={()} or child.leaf is None:
                raise RuntimeError("COMMUTING_NEAREST_FINAL_INTERFACE")
            idx,target=child.leaf
            distance=costs[()]
            if best is not None and (distance,idx)>=(best[0],best[1]):
                continue
            state=()
            pieces=[]
            storage.fits(2*storage.tuple_bytes(distance))
            for catalogue,parent in zip(reversed(catalogues),reversed(links+[back])):
                check()
                state,rep=parent[state]
                pieces.append(_word(catalogue,rep,labels,check))
            word=tuple(x for piece in reversed(pieces) for x in piece)
            if state!=() or len(word)!=distance:
                raise RuntimeError("COMMUTING_NEAREST_DISTANCE_MISMATCH")
            best=(distance,idx,target,word)
        else:
            links.append(back)
            stack.append(expand(depth+1,costs,child))
    return best,transitions,peak,nodes,expansions


def _prepare_model(graph,targets,storage, *, split_nearest=False, rectangle_nearest=False, symbolic_nearest=False,regular_window_extra=None):
    check=storage.check
    start=tuple(graph.start)
    if graph.action_kind=="matrix":
        factors=_matrix_factors(graph,storage,allow_dense_shared=split_nearest or rectangle_nearest)
    elif graph.action_kind=="permutation":
        factors=_permutation_factors(graph,storage,allow_dense_shared=split_nearest or rectangle_nearest)
    else:
        return None
    if factors is None or len(factors)<2:
        return None
    positions,rows,maps=zip(*factors)
    identities=tuple(tuple(range(len(r))) for r in rows)
    # Preserve all original label aliases for other contracts. Nearest
    # may select one original ID per equal unit-cost map.
    aliases={}
    identity_labels=[]
    for g,move in enumerate(zip(*maps)):
        check()
        if move==identities:
            identity_labels.append(g)
        else:
            aliases.setdefault(move,[]).append(g)
    moves=tuple(aliases)
    aliases=tuple(tuple(v) for v in aliases.values())
    labels=tuple(v[0] for v in aliases)
    if not moves or (len(moves)<2 and not rectangle_nearest):
        return None
    active=tuple(tuple(g for g,m in enumerate(moves) if m[f]!=identities[f])
                 for f in range(len(rows)))
    eligible_memo=None
    def project_targets():
        nonlocal eligible_memo
        if eligible_memo is not None:return eligible_memo
        index=[]
        for rr in rows:
            check();storage.retain(len(rr)*(3*storage.pointer+storage.tuple_bytes(2)))
            index.append({r:i for i,r in enumerate(rr)})
        active_positions={p for block in positions for p in block}
        fixed=tuple(i for i in range(len(start)) if i not in active_positions)
        eligible=[]
        for i,target in targets:
            check()
            if any(target[p]!=start[p] for p in fixed):continue
            codes=tuple(table.get(tuple(target[p] for p in block)) for table,block in zip(index,positions))
            if all(c is not None for c in codes):eligible.append((i,target,codes))
        eligible_memo=eligible
        return eligible_memo
    if symbolic_nearest and len(moves)>1 and all(sum(a!=b for a,b in zip(m,identities))>1 for m in moves):
        from .regular_abelian_paths import compile_regular_abelian_factor_paths
        eligible=project_targets()
        candidate=compile_regular_abelian_factor_paths(rows,moves,labels,aliases,tuple(identity_labels),eligible,
                                                         storage,extra=regular_window_extra)
        if candidate is not None:
            return rows,moves,labels,aliases,tuple(identity_labels),("regular_abelian",candidate),eligible,{}
    cert=alias_independence(moves,storage)
    def usable(cert):
        groups=_commuting_components(cert,check)
        if len(groups)<2:
            return False
        owner={g:i for i,group in enumerate(groups) for g in group}
        # Some factor must finish before the last group in a possible
        # order. The scheduler can enforce this when greedy fails.
        return any(a and len({owner[g] for g in a})<len(groups) for a in active)
    reversible=None
    def reverse_labels():
        nonlocal reversible
        if reversible is None:
            # Only buy reverse admission for a candidate lacking the
            # preferred separator. Check each distinct exact table once.
            cache={}
            def bijection(m):
                check()
                key=id(m)
                if key not in cache:
                    storage.fits(len(m)+getsizeof(bytearray()))
                    seen=bytearray(len(m))
                    valid=True
                    for x in m:
                        check()
                        if seen[x]:
                            valid=False;break
                        seen[x]=1
                    storage.retain(getsizeof(key)+3*storage.pointer)
                    cache[key]=valid
                return cache[key]
            reversible=tuple(all(bijection(m) for m in move) for move in moves)
        return reversible
    def split_usable(relation):
        if not split_nearest:return False
        groups=_commuting_components(relation,check)
        if len(groups)<2:return False
        rev=reverse_labels()
        return any(all(rev[g] for g in group) for group in groups)
    def rectangle_usable():
        return rectangle_nearest and not all(reverse_labels())
    dense_shared=all(not a or len(a)==len(moves) for a in active)
    class_facts={}
    if not usable(cert) and not (dense_shared and len(_commuting_components(cert,check))>=2):
        if dense_shared and not (split_nearest or rectangle_nearest):
            return None
        # A dense shared component may still have exact quotient
        # coordinates, even when all effective maps are irreversible.
        classes=ClassCommutation(moves,storage,cert,bounded_catalogue=True)
        allowance=classes.input_reads
        if split_nearest and dense_shared:
            allowance=max(allowance,sum(len(rr)*len(rr[0])*len(set(mm))
                                       for rr,mm in zip(rows,maps)))
        cert=classes.refine(max_reads=allowance,
            accept=None if dense_shared else usable)
        class_facts=classes.evidence()
        if not usable(cert) and not split_usable(cert) and not rectangle_usable() and not symbolic_nearest:
            return None
    groups=_commuting_components(cert,check)
    schedule=_separator_order(groups,active,rows,check) if usable(cert) else None
    if schedule is not None and not any(stage[4] for stage in schedule[:-1]):
        schedule=None
    alternative=None
    if schedule is None:
        if split_usable(cert):alternative="split"
        elif rectangle_usable():alternative="rectangle"
        elif symbolic_nearest:alternative="symbolic"
        else:return None
    eligible=project_targets()
    facts=dict(commuting_path_method=("target_constrained_separator" if schedule is not None else
                                      "cross_commuting_split" if alternative=="split" else "symbolic_product_frontier" if alternative=="symbolic" else "rectangular_reverse"),
               commuting_path_factors=len(rows),
               commuting_path_local_states=sum(map(len,rows)),
               commuting_path_groups=len(groups),
               commuting_path_peak_domain=(max(prod(len(rows[f]) for f in stage[3]) for stage in schedule)
                                             if schedule is not None else prod(map(len,rows))),
               commuting_path_projected_targets=len(eligible),
               commuting_path_requested_targets=len(targets))
    facts.update(class_facts)
    if schedule is None:
        schedule=(alternative,groups,reversible)
        if symbolic_nearest:
            # Algebraic separators already proved on the original
            # factors remain first. The difficult shared-interface
            # routes can remove exact rooted functional dependencies
            # before acquiring joint or symbolic states.
            from .factor_dependencies import compress_factors
            compressed=compress_factors(rows,moves,storage)
            if compressed is not None:
                compatible=[]
                for i,target,codes in eligible:
                    check();reduced=compressed.project_target(codes)
                    if reduced is not None:compatible.append((i,target,reduced))
                facts.update(compressed.facts,
                             factor_dependency_inconsistent_targets=len(eligible)-len(compatible))
                eligible=compatible
                rows=tuple(compressed.original_rows[i] for i in compressed.representatives)
                moves=compressed.moves
                facts.update(commuting_path_factors=len(rows),
                             commuting_path_local_states=sum(map(len,rows)),
                             commuting_path_projected_targets=len(eligible),
                             commuting_path_peak_domain=prod(map(len,rows)))
                if len(rows)==1:
                    # The actual root-local orbit is the complete
                    # physical graph. A single separator stage is the
                    # exact direct path/window contract, including aliases.
                    schedule=((tuple(range(len(moves))),(0,),(),(),(0,)),)
                    facts.update(commuting_path_method="rooted_factor_homomorphism_single_orbit")
            if schedule[0] in ("symbolic","rectangle","split"):
                from .factor_fusion import fuse_factors
                fusion=fuse_factors(rows,moves,storage,dominance_only=True)
                if fusion is not None:
                    compatible=[]
                    for i,target,codes in eligible:
                        check();reduced=fusion.project_target(codes)
                        if reduced is not None:compatible.append((i,target,reduced))
                    facts.update(fusion.facts,factor_fusion_inconsistent_targets=len(eligible)-len(compatible))
                    eligible=compatible
                    rows=fusion.physical_rows(storage);moves=fusion.moves
                    facts.update(commuting_path_factors=len(rows),
                                 commuting_path_local_states=sum(map(len,rows)),
                                 commuting_path_projected_targets=len(eligible),
                                 commuting_path_peak_domain=prod(map(len,rows)))
                    if len(rows)==1:
                        schedule=((tuple(range(len(moves))),(0,),(),(),(0,)),)
                        facts.update(commuting_path_method="fused_single_orbit")
    return rows,moves,labels,aliases,tuple(identity_labels),schedule,eligible,facts


@optional_proof
def compile_commuting_nearest(graph,targets,check=None):
    """Prove the nearest indexed target, including exact absence, or decline.

    All target computation completes before selecting this analytic path.
    A lease or memory failure is not reported as an unreachable target.
    """
    from time import perf_counter
    started=perf_counter()
    storage=ProofStorage(check)
    check=storage.check
    targets=tuple(sorted((i,tuple(t)) for i,t in targets))
    if not targets:
        return CommutingNearest(None,{"commuting_path_method":"empty_active_targets"})
    start=tuple(graph.start)
    for i,t in targets:
        check()
        if t==start:
            return CommutingNearest((0,i,t,()),{"commuting_path_method":"root"})
    model=_prepare_model(graph,targets,storage,split_nearest=True,rectangle_nearest=True,symbolic_nearest=True)
    if model is None:
        return None
    rows,moves,labels,_,_,schedule,eligible,facts=model
    if schedule[0]=="regular_abelian":return schedule[1]
    if schedule[0] in ("split","rectangle"):
        groups=schedule[1];rev=schedule[2]
        if len(groups)>2 or (len(groups)==2 and not all(rev)):
            from .multi_quotient_path import recover_targets
            recovered=recover_targets(rows,moves,labels,groups,rev,eligible,storage,attempt=facts,allow_collisions=True)
            if recovered is not None:
                facts.update(recovered.facts)
                return QuotientNearest(recovered.witness,facts)
            storage.refresh()
    def symbolic():
        from .symbolic_joined_layers import symbolic_nearest
        prior=perf_counter()-started
        result=symbolic_nearest(rows,moves,labels,eligible,storage)
        if result is None:return None
        best,info=result;facts.update(info,symbolic_path_prior_proposal_seconds=prior)
        cls=StabilizerNearest if info.get("commuting_path_method")=="reversible_tuple_stabilizer_exclusion" else SymbolicNearest
        return cls(best,facts)
    if schedule[0]=="symbolic":return symbolic()
    if schedule[0]=="rectangle":
        from .rectangle_nearest import rectangle_nearest
        # A certified fusion strictly decreases both local-map storage
        # and ambient product capacity. On actual fused controls the
        # compact forward proof was far cheaper than rectangle merging.
        # Retain the exact rectangle fallback if this proposal declines.
        attempted_symbolic=bool(facts.get("factor_fusion_dominance_only"))
        if attempted_symbolic:
            result=symbolic()
            if result is not None:return result
            storage.refresh()
        try:
            best,rectangle_facts=rectangle_nearest(rows,moves,labels,eligible,storage)
        except (ProofUnavailable,MemoryError):
            if attempted_symbolic:return None
            storage.refresh();return symbolic()
        facts.update(rectangle_facts)
        return RectangularNearest(best,facts)
    if schedule[0]=="split":
        from .commuting_split import split_nearest
        try:
            best,split_facts=split_nearest(rows,moves,labels,schedule[1],schedule[2],eligible,storage)
        except (ProofUnavailable,MemoryError):
            storage.refresh();return symbolic()
        facts.update(split_facts)
        return CommutingSplitNearest(best,facts)
    if not eligible:
        return CommutingNearest(None,facts)
    catalogues,reps,component_work=_catalogues(rows,moves,schedule,storage)
    best,total,peak,nodes,expansions=_target_trie_path(catalogues,eligible,labels,storage)
    # The public analytic output path independently replays the one
    # selected witness in the original graph before writing it.
    facts.update(commuting_path_root_representatives=reps,
                 commuting_path_component_applications=component_work,
                 commuting_path_transitions=total,
                 commuting_path_peak_entries=peak,
                 commuting_path_target_trie_nodes=nodes,
                 commuting_path_expanded_prefixes=expansions)
    return CommutingNearest(best,facts)
