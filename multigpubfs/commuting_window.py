"""Exact bounded labeled walks through a cross-commuting separator.

The length distribution is composed with binomial shuffle factors.
All original label aliases, loops, and longer local words are retained.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import comb
from sys import getsizeof

from .commuting_nearest import CommutingNearest,_prepare_model,_target_trie,_target_trie_path
from .structural_storage import ProofStorage,ProofProgress,optional_proof


@dataclass
class _Component:
    catalogue: tuple
    edges: tuple
    incoming: tuple
    by_length: list | None = None
    by_rep: tuple | None = None


def _component(group,support,before,after,finished,projected,aliases,storage):
    check=storage.check
    root=(0,)*len(support)
    seen={root:0}
    states=[root]
    costs=[0]
    parents=[None]
    edges=[]
    incoming=[[]]
    progress=ProofProgress(check)
    previous_size=getsizeof(seen)
    for i,state in enumerate(states):
        check()
        out=[]
        for g,move in enumerate(projected):
            check()
            child=tuple(m[v] for m,v in zip(move,state))
            j=seen.get(child)
            if j is None:
                j=seen[child]=len(states)
                parent=(i,g)
                storage.retain(getsizeof(child)+getsizeof(parent)+6*storage.pointer)
                states.append(child)
                costs.append(costs[i]+1)
                parents.append(parent)
                incoming.append([])
                if getsizeof(seen)!=previous_size:
                    storage.refresh()
                    previous_size=getsizeof(seen)
            edge=(j,aliases[g])
            back=(i,aliases[g])
            storage.retain(getsizeof(edge)+getsizeof(back)+2*storage.pointer)
            out.append(edge)
            incoming[j].append(back)
        edges.append(tuple(out))
        progress.advance(len(projected),(len(states)-i-1)*len(projected))
    catalogue=(group,support,before,after,finished,projected,costs,parents)
    storage.refresh()
    return _Component(catalogue,tuple(edges),tuple(tuple(x) for x in incoming))


def _local_counts(component,maximum,storage):
    check=storage.check
    # One entry for each root-local state and *actual* reachable length.
    # A loop or duplicate label remains a distinct word.
    tables=[{0:1}]
    by_rep=[[] for _ in component.edges]
    by_rep[0].append((0,1))
    for length in range(1,maximum+1):
        check()
        after=defaultdict(int)
        for source,count in tables[-1].items():
            check()
            for target,labels in component.edges[source]:
                check()
                if target not in after:
                    storage.retain(3*storage.pointer+getsizeof(target))
                after[target]+=count*len(labels)
        for row,count in after.items():
            check()
            storage.retain(getsizeof(count)+storage.tuple_bytes(2)+storage.pointer)
            by_rep[row].append((length,count))
        tables.append(dict(after))
        if not after:
            break
        storage.refresh()
    component.by_length=tables
    component.by_rep=tuple(tuple(x) for x in by_rep)


def _window_stage(component,counts,node,maximum,storage):
    """Length-indexed counts and choices for all actual trie children."""
    check=storage.check
    group,support,before,after,finished,moves,_,parents=component.catalogue
    prev_index={f:i for i,f in enumerate(before)}
    support_index={f:i for i,f in enumerate(support)}
    replay={}
    def chain(s):
        projected=tuple(s[prev_index[f]] if f in prev_index else 0 for f in support)
        if projected in replay:
            return replay[projected]
        result=[projected]
        for i in range(1,len(parents)):
            check()
            prior,g=parents[i]
            child=tuple(m[x] for m,x in zip(moves[g],result[prior]))
            storage.retain(getsizeof(child)+storage.pointer)
            result.append(child)
        storage.retain(getsizeof(result)+getsizeof(projected)+storage.pointer)
        replay[projected]=result
        return result
    children={}
    transitions=0
    progress=ProofProgress(check)
    # Each incoming key checks every representative. Local lengths
    # can be pruned, so do not price their entire lists as forced.
    visits=len(component.edges)
    pending=len(counts)*visits
    for prev,multiplicity in counts.items():
        state,a=prev
        images=chain(state)
        for rep,child in enumerate(images):
            check()
            values=component.by_rep[rep]
            if not values:
                continue
            output=tuple(child[support_index[f]] for f in finished)
            next_node=node.children.get(output)
            if next_node is None:
                continue
            live=tuple(child[support_index[f]] if f in support_index
                       else state[prev_index[f]] for f in after)
            for b,nwords in values:
                check()
                length=a+b
                if length>maximum:
                    break
                if next_node not in children:
                    storage.retain(2*getsizeof({})+storage.tuple_bytes(2)+storage.pointer)
                    children[next_node]=(defaultdict(int),defaultdict(list))
                following,back=children[next_node]
                key=(live,length)
                if key not in following:
                    storage.retain(getsizeof(key)+getsizeof(live)+getsizeof(length)+4*storage.pointer)
                # Every shuffle of the earlier labeled prefix and this
                # component word is distinct and has the same endpoint.
                following[key]+=multiplicity*nwords*comb(length,b)
                edge=(prev,rep,b)
                storage.retain(getsizeof(edge)+getsizeof(following[key])+storage.pointer)
                back[key].append(edge)
                transitions+=1
        pending-=visits
        progress.advance(visits,pending)
    order=sorted(children,key=lambda n:n.minimum)
    def consume():
        for child in order:
            following,back=children.pop(child)
            yield child,following,back
    return consume(),transitions


def _window_trie(components,eligible,minimum,maximum,storage):
    check=storage.check
    root,nodes=_target_trie([c.catalogue for c in components],eligible,storage)
    transitions=expansions=0
    def expand(stage,counts,node):
        nonlocal transitions,expansions
        it,work=_window_stage(components[stage],counts,node,maximum,storage)
        transitions+=work
        expansions+=1
        return it
    stack=[expand(0,{((),0):1},root)]
    links=[]
    plans=[]
    histogram=defaultdict(int)
    while stack:
        check()
        depth=len(stack)-1
        item=next(stack[-1],None)
        if item is None:
            stack.pop()
            if links:links.pop()
            storage.refresh()
            continue
        child,counts,back=item
        if depth==len(components)-1:
            if any(state for state,_ in counts) or child.leaf is None:
                raise RuntimeError("COMMUTING_WINDOW_FINAL_INTERFACE")
            hist={length:n for (_,length),n in counts.items() if length>=minimum}
            if hist:
                idx,_=child.leaf
                history=tuple(links+[back])
                storage.retain(getsizeof(history)+getsizeof(hist)+sum(map(getsizeof,hist.values())))
                plans.append((idx,hist,history))
                for length,n in hist.items():
                    histogram[length]+=n
        else:
            links.append(back)
            stack.append(expand(depth+1,counts,child))
    return tuple(sorted(plans,key=lambda p:p[0])),histogram,transitions,nodes,expansions


def _decompositions(links,length,check,*,root=(),terminal=()):
    """Emit one (root-local state, length) choice for every component."""
    end=(terminal,length)
    if not links or end not in links[-1]:
        return
    stack=[iter(links[-1][end])]
    chosen=[]
    while stack:
        check()
        stage=len(links)-len(stack)
        item=next(stack[-1],None)
        if item is None:
            stack.pop()
            if chosen:chosen.pop()
            continue
        prev,rep,b=item
        if stage==0:
            if prev!=(root,0):
                raise RuntimeError("COMMUTING_WINDOW_ROOT")
            yield tuple(reversed(chosen+[(rep,b)]))
        else:
            chosen.append((rep,b))
            stack.append(iter(links[stage-1][prev]))


def _local_words(component,rep,length,check):
    if not length:
        if rep==0:yield ()
        return
    def choices(state,left):
        if left-1>=len(component.by_length):return
        prior_table=component.by_length[left-1]
        for prior,labels in component.incoming[state]:
            if prior in prior_table:
                for label in labels:
                    yield prior,label
    stack=[choices(rep,length)]
    reverse=[]
    while stack:
        check()
        left=length-len(stack)+1
        item=next(stack[-1],None)
        if item is None:
            stack.pop()
            if reverse:reverse.pop()
            continue
        prior,label=item
        if left==1:
            if prior==0:yield tuple(reversed(reverse+[label]))
        else:
            reverse.append(label)
            stack.append(choices(prior,left-1))


def _word_product(components,choices,check):
    stack=[_local_words(components[0],*choices[0],check)]
    words=[]
    while stack:
        check()
        i=len(stack)-1
        word=next(stack[-1],None)
        if word is None:
            stack.pop()
            if words:words.pop()
            continue
        if i==len(components)-1:
            yield tuple(words+[word])
        else:
            words.append(word)
            stack.append(_local_words(components[i+1],*choices[i+1],check))


def _shuffles(words,check):
    length=sum(map(len,words))
    if not length:
        yield ()
        return
    offsets=[0]*len(words)
    def choices():
        return iter(range(len(words)))
    stack=[choices()]
    chosen=[]
    word=[]
    while stack:
        check()
        i=next(stack[-1],None)
        if i is None:
            stack.pop()
            if chosen:
                j=chosen.pop()
                offsets[j]-=1
                word.pop()
            continue
        if offsets[i]>=len(words[i]):
            continue
        label=words[i][offsets[i]]
        if len(word)+1==length:
            yield tuple(word+[label])
        else:
            offsets[i]+=1
            chosen.append(i)
            word.append(label)
            stack.append(choices())


@dataclass
class CommutingWindow:
    proof: object
    components: tuple
    targets: tuple
    exact_count: int | None
    facts: dict
    backend = "analytic_commuting_separator_window"

    @property
    def count(self):
        return self.exact_count

    def evidence(self):
        return dict(self.facts)

    def candidates(self,length,check):
        for idx,hist,links in self.targets:
            if not hist.get(length):
                continue
            for choices in _decompositions(links,length,check):
                for words in _word_product(self.components,choices,check):
                    for word in _shuffles(words,check):
                        yield word,idx


@optional_proof
def compile_commuting_window(graph,targets,extra,check=None):
    from time import perf_counter
    started=perf_counter()
    storage=ProofStorage(check)
    check=storage.check
    targets=tuple(sorted((i,tuple(t)) for i,t in targets))
    if not targets:
        proof=CommutingNearest(None,{"commuting_path_method":"empty_active_targets"})
        return CommutingWindow(proof,(),(),0,{})
    model=_prepare_model(graph,targets,storage,split_nearest=True,rectangle_nearest=True,symbolic_nearest=True,
                         regular_window_extra=extra)
    if model is None:
        return None
    rows,moves,labels,aliases,identity_labels,schedule,eligible,facts=model
    if schedule[0]=="regular_abelian":return schedule[1]
    def symbolic():
        from .symbolic_word_window import compile_symbolic_word_window
        facts["symbolic_window_prior_proposal_seconds"]=perf_counter()-started
        return compile_symbolic_word_window(rows,moves,labels,aliases,identity_labels,eligible,facts,extra,storage)
    if schedule[0]=="symbolic":return symbolic()
    if schedule[0] in ("split","rectangle"):
        groups=schedule[1];rev=schedule[2]
        if len(groups)>2 or (len(groups)==2 and not all(rev)):
            from .multi_quotient_path import recover_targets,compile_quotient_window
            from .structural_storage import ProofUnavailable
            recovered=recover_targets(rows,moves,labels,groups,rev,eligible,storage,attempt=facts,allow_collisions=True,retain_fibers=True)
            if recovered is not None:
                try:
                    return compile_quotient_window(recovered,aliases,identity_labels,extra,dict(facts),storage)
                except (ProofUnavailable,MemoryError):
                    del recovered
            storage.refresh()
        from .factor_word_window import compile_factor_word_window
        from .structural_storage import ProofUnavailable
        try:
            result=compile_factor_word_window(rows,moves,labels,aliases,identity_labels,
                                              schedule,eligible,facts,extra,storage)
        except (ProofUnavailable,MemoryError):
            result=None
        if result is not None:return result
        storage.refresh();return symbolic()
    if not eligible:
        proof=CommutingNearest(None,facts)
        return CommutingWindow(proof,(),(),0,{})
    components=[]
    for group,support,before,after,finished in schedule:
        check()
        projected=tuple(tuple(moves[g][f] for f in support) for g in group)
        components.append(_component(group,support,before,after,finished,projected,
                                     tuple(aliases[g] for g in group),storage))
    # Reuse the very same shortest-root circuits for the nearest proof.
    best,work,peak,nodes,expansions=_target_trie_path(
        [c.catalogue for c in components],eligible,labels,storage)
    facts.update(commuting_path_transitions=work,commuting_path_peak_entries=peak,
                 commuting_path_target_trie_nodes=nodes,commuting_path_expanded_prefixes=expansions)
    proof=CommutingNearest(best,facts)
    if best is None:
        return CommutingWindow(proof,(),(),0,{})
    minimum=best[0]
    maximum=minimum+extra
    from .graph_definition import I64_MAX
    if maximum>I64_MAX:
        # Preserve the public LENGTH_RANGE result once a real nearest
        # witness exists; do not claim a nonexistent window count.
        return CommutingWindow(proof,(),(),None,{"commuting_window_length_range":False})
    if identity_labels:
        # One zero-width local component, with distinctly labeled loops.
        components.append(_component((0,),(),(),(),(),((),),(identity_labels,),storage))
    # Every total nonempty local alphabet has at least one word at
    # every length, so these retained dictionaries and list references
    # are compulsory even before counting more reachable states.
    storage.fits(len(components)*(maximum+1)*(getsizeof({0:1})+storage.pointer))
    for component in components:
        check()
        _local_counts(component,maximum,storage)
    plans,histogram,transitions,window_nodes,window_expansions=_window_trie(
        components,eligible,minimum,maximum,storage)
    total=sum(histogram.values())
    if not total or min(histogram)!=minimum:
        raise RuntimeError("COMMUTING_WINDOW_DISTANCE_PARITY")
    evidence=dict(commuting_window_components=len(components),
                  commuting_window_root_states=sum(len(c.edges) for c in components),
                  commuting_window_local_length_entries=sum(len(t) for c in components for t in c.by_length),
                  commuting_window_transitions=transitions,
                  commuting_window_target_trie_nodes=window_nodes,
                  commuting_window_expanded_prefixes=window_expansions,
                  commuting_window_identity_labels=len(identity_labels),
                  commuting_window_lengths=[{"length":d,"count":n} for d,n in sorted(histogram.items())])
    return CommutingWindow(proof,tuple(components),tuple(plans),total,evidence)
