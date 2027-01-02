"""Exact nearest and full labelled windows in hidden shared affine factors.

A profile records local private-word distances for one common ordered
shared subsequence. Min-plus monotonicity justifies dominance for all
continuations; no joint Cartesian state table is built.
"""
from collections import deque
from dataclasses import dataclass
from math import inf,prod
from sys import getsizeof

from .coupled_layers import _close,_advance,_dominates,_ProfileDominance
from .fitting_coupled_product import compile_fitting_maps
from .graph_definition import I64_MAX
from .structural_storage import ProofStorage,ProofProgress,optional_proof


@dataclass(frozen=True)
class _Alphabet:
    sizes:tuple
    moves:tuple
    aliases:tuple
    private:tuple
    shared:tuple
    edges:tuple
    reverse:tuple

    @classmethod
    def from_model(cls,model,storage,*,need_reverse):
        sizes=tuple(map(len,model.states));identities=tuple(tuple(range(n)) for n in sizes)
        # All global labels induce a tuple of exact total local maps.
        # Equal maps share evaluation; retain every original label ID.
        aliases={}
        for label,move in enumerate(zip(*model.maps)):
            storage.check();aliases.setdefault(move,[]).append(label)
        moves=tuple(aliases);labels=tuple(tuple(a) for a in aliases.values())
        private=[[] for _ in sizes];shared=[]
        for g,move in enumerate(moves):
            storage.check()
            active=[i for i,m in enumerate(move) if m!=identities[i]]
            if len(active)==1:private[active[0]].append(g)
            elif active:shared.append(g)
        if not shared:return None
        edges=[];reverse=[]
        for i,n in enumerate(sizes):
            storage.check();rows=[];rev=[set() for _ in range(n)] if need_reverse else None
            for x in range(n):
                storage.check()
                row=tuple(dict.fromkeys(moves[g][i][x] for g in private[i]))
                rows.append(row)
                if rev is not None:
                    for y in row:rev[y].add(x)
            storage.retain(storage.tuple_bytes(n)+sum(getsizeof(r) for r in rows))
            edges.append(tuple(rows))
            if rev is not None:
                storage.retain(storage.tuple_bytes(n)+sum(getsizeof(r) for r in rev))
                reverse.append(tuple(tuple(sorted(r)) for r in rev))
        return cls(sizes,moves,labels,tuple(tuple(p) for p in private),tuple(shared),tuple(edges),tuple(reverse))


def _seed(alphabet,codes,reverse,check):
    edges=alphabet.reverse if reverse else alphabet.edges
    return tuple(_close([0 if x==code else inf for x in range(n)],edge,check)
                 for n,code,edge in zip(alphabet.sizes,codes,edges))


def _child(alphabet,profile,g,reverse,cap,check):
    out=[];minimum=0
    for i,(row,move) in enumerate(zip(profile,alphabet.moves[g])):
        check()
        if reverse:
            cost=_close([row[x] for x in move],alphabet.reverse[i],check)
        else:
            cost=_advance(row,move,alphabet.edges[i],check)
        floor=min(cost)
        if floor==inf:return None
        minimum+=floor
        if minimum>cap:return None
        out.append(cost)
    # Nonnegative private cost cannot become smaller under a shared
    # push/pull followed by private closure. Even allowing all other
    # factors their current minima, these entries cannot meet the cap.
    out=tuple(tuple(v if v<=bound else inf for v in row)
              for row,bound in ((r,cap-minimum+min(r)) for r in out))
    return out


def _cost(profile,codes,depth,cap):
    value=depth
    for row,code in zip(profile,codes):
        value+=row[code]
        if value>cap:return inf
    return value


def _retain_profile(storage,p):
    storage.retain(getsizeof(p)+sum(getsizeof(row)+sum(getsizeof(v) for v in row if v!=inf)
                                     for row in p)+5*storage.pointer)


@dataclass(frozen=True)
class _ProfileSolutions:
    alphabet:object
    root:tuple
    parents:dict
    found:dict

    def word(self,codes,storage):
        distance,p=self.found[codes];shared=[]
        while p!=self.root:
            storage.check();p,g=self.parents[p];shared.append(g)
        shared.reverse()
        storage.fits(storage.tuple_bytes(distance)+distance*storage.pointer)
        word=_witness(self.alphabet,tuple(shared),codes,storage)
        if len(word)!=distance:raise RuntimeError("FITTING_SHARED_WITNESS_DISTANCE")
        return word,len(shared)


def _profile_search(alphabet,eligible,storage,*,all_targets=False):
    check=storage.check
    cap=prod(alphabet.sizes)-1
    root=_seed(alphabet,(0,)*len(alphabet.sizes),False,check)
    queue=deque([root]);depths={root:0};parents={};best=None;found={}
    _retain_profile(storage,root)
    dominance=_ProfileDominance(len(alphabet.shared),storage)
    progress=ProofProgress(check);work=0;footprint=getsizeof(depths)+getsizeof(parents)
    while queue:
        check();p=queue.popleft();depth=depths[p]
        if depth>cap:continue
        for idx,target,codes in eligible:
            check();d=_cost(p,codes,depth,cap)
            if d==inf:continue
            if all_targets:
                prior=found.get(codes)
                if prior is None or d<prior[0]:
                    if prior is None:storage.retain(getsizeof(codes)+5*storage.pointer+getsizeof(d))
                    found[codes]=(d,p)
                    if len(found)==len(eligible):cap=max(x[0] for x in found.values())
            elif best is None or (d,idx)<best[:2]:
                best=d,idx,target,codes;found={codes:(d,p)};cap=d
        if depth>=cap:continue
        for g in alphabet.shared:
            check();child=_child(alphabet,p,g,False,cap-depth-1,check);work+=1
            if child is None or child in depths:continue
            if _dominates(root,child,depth+1,check) or dominance.dominates(p,child,depth+1,depths):continue
            _retain_profile(storage,child);depths[child]=depth+1;parents[child]=(p,g);queue.append(child)
            current=getsizeof(depths)+getsizeof(parents)
            if current!=footprint:storage.refresh();footprint=current
        progress.advance(len(alphabet.shared),len(queue)*len(alphabet.shared))
    facts=dict(shared_forward_profiles=len(depths),shared_forward_advances=work,
               shared_forward_dominance_checks=dominance.checked,
               shared_forward_dominance_pruned=dominance.pruned)
    return best,_ProfileSolutions(alphabet,root,parents,found),facts


def _nearest_profiles(alphabet,eligible,storage):
    best,solutions,facts=_profile_search(alphabet,eligible,storage)
    if best is None:return None,facts
    distance,idx,target,codes=best
    word,shared=solutions.word(codes,storage)
    facts["shared_witness_events"]=shared
    return (distance,idx,target,word),facts


def _component_alphabets(alphabet,check):
    """Connected actual label supports are independent word alphabets."""
    n=len(alphabet.sizes);parents=list(range(n));supports=[]
    def root(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    ids=tuple(tuple(range(k)) for k in alphabet.sizes)
    for move in alphabet.moves:
        check();active=tuple(i for i,m in enumerate(move) if m!=ids[i]);supports.append(active)
        for i in active[1:]:parents[root(i)]=root(active[0])
    parts={}
    for i in range(n):parts.setdefault(root(i),[]).append(i)
    if len(parts)==1:return ((tuple(range(n)),alphabet),)
    out=[]
    for factors in parts.values():
        check();factors=tuple(factors);fset=set(factors)
        labels=tuple(g for g,s in enumerate(supports) if s and s[0] in fset)
        if any(not set(supports[g])<=fset for g in labels):raise RuntimeError("SHARED_COMPONENT_SUPPORT")
        remap={g:k for k,g in enumerate(labels)}
        sub=_Alphabet(tuple(alphabet.sizes[i] for i in factors),
            tuple(tuple(alphabet.moves[g][i] for i in factors) for g in labels),
            tuple(alphabet.aliases[g] for g in labels),
            tuple(tuple(remap[g] for g in alphabet.private[i]) for i in factors),
            tuple(remap[g] for g in alphabet.shared if g in remap),
            tuple(alphabet.edges[i] for i in factors),
            tuple(alphabet.reverse[i] for i in factors) if alphabet.reverse else ())
        out.append((factors,sub))
    return tuple(out)


def _group_nearest(components,eligible,storage):
    check=storage.check;solutions=[];facts={};local_minima={}
    for factors,sub in components:
        check();storage.refresh()
        codes=tuple(dict.fromkeys(tuple(t[i] for i in factors) for _,_,t in eligible))
        projected=tuple((i,t,t) for i,t in enumerate(codes))
        _,sol,info=_profile_search(sub,projected,storage,all_targets=True)
        solutions.append(sol)
        for key,value in info.items():facts[key]=facts.get(key,0)+value
    best=None
    for idx,target,codes in eligible:
        check();local=tuple(tuple(codes[i] for i in f) for f,_ in components)
        minima=tuple(sol.found.get(t,(inf,None))[0] for sol,t in zip(solutions,local))
        if inf in minima:continue
        storage.retain(getsizeof(codes)+getsizeof(minima)+sum(map(getsizeof,minima))+3*storage.pointer)
        local_minima[codes]=minima;distance=sum(minima)
        if best is None or (distance,idx)<best[:2]:best=distance,idx,target,codes
    facts["shared_path_independent_components"]=len(components)
    if best is None:return None,facts,local_minima
    distance,idx,target,codes=best;words=[];shared=0
    for (factors,_),sol in zip(components,solutions):
        local=tuple(codes[i] for i in factors);word,n=sol.word(local,storage)
        words.extend(word);shared+=n
    if len(words)!=distance:raise RuntimeError("SHARED_COMPONENT_DISTANCE")
    facts["shared_witness_events"]=shared
    return (distance,idx,target,tuple(words)),facts,local_minima


def _local_witness(alphabet,i,shared,target,storage):
    """0-1 shortest private path for a fixed shared-word schedule."""
    check=storage.check;n=alphabet.sizes[i];length=len(shared)
    start=(0,0);terminal=(length,target)
    queue=deque([(start,0)]);dist={start:0};parents={}
    storage.retain(getsizeof(start)+8*storage.pointer)
    while queue:
        check();p,d=queue.popleft();phase,x=p
        if dist[p]!=d:continue
        if p==terminal:break
        if phase<length:
            child=(phase+1,alphabet.moves[shared[phase]][i][x])
            if d<dist.get(child,inf):
                if child not in dist:storage.retain(getsizeof(child)+8*storage.pointer)
                dist[child]=d;parents[child]=(p,None);queue.appendleft((child,d))
        for g in alphabet.private[i]:
            check();child=(phase,alphabet.moves[g][i][x])
            if d+1<dist.get(child,inf):
                if child not in dist:storage.retain(getsizeof(child)+8*storage.pointer)
                dist[child]=d+1;parents[child]=(p,g);queue.append((child,d+1))
    if terminal not in dist:raise RuntimeError("FITTING_SHARED_LOCAL_WITNESS")
    segments=[[] for _ in range(length+1)];p=terminal
    while p!=start:
        check();prior,g=parents[p]
        if g is not None:segments[p[0]].append(alphabet.aliases[g][0])
        p=prior
    if sum(map(len,segments))!=dist[terminal]:raise RuntimeError("FITTING_SHARED_LOCAL_COST")
    return tuple(tuple(reversed(s)) for s in segments)


def _witness(alphabet,shared,codes,storage):
    segments=[]
    for i,target in enumerate(codes):
        storage.check();storage.refresh();segments.append(_local_witness(alphabet,i,shared,target,storage))
    word=[]
    for phase in range(len(shared)+1):
        storage.check()
        for local in segments:word.extend(local[phase])
        if phase<len(shared):word.append(alphabet.aliases[shared[phase]][0])
    # Verify exact labelled local execution before returning the witness.
    by_label={label:g for g,a in enumerate(alphabet.aliases) for label in a}
    state=(0,)*len(codes)
    for label in word:
        storage.check();state=tuple(m[x] for m,x in zip(alphabet.moves[by_label[label]],state))
    if state!=codes:raise RuntimeError("FITTING_SHARED_WITNESS_ENDPOINT")
    return tuple(word)


@dataclass(frozen=True)
class _SuffixProfiles:
    rows:tuple
    advances:int
    def distance(self,state,remaining,check):
        best=inf
        for depth,p in self.rows:
            check()
            if depth>min(remaining,best):break
            best=min(best,_cost(p,state,depth,min(remaining,best)))
        return best

    def feasible(self,state,remaining,check):
        for depth,p in self.rows:
            check()
            if depth>remaining:break
            if _cost(p,state,depth,remaining)!=inf:return True
        return False


@dataclass(frozen=True)
class _GroupedSuffixProfiles:
    components:tuple
    minima:tuple

    @property
    def advances(self):return sum(p.advances for _,_,_,p in self.components)

    @property
    def profile_count(self):return sum(len(p.rows) for _,_,_,p in self.components)

    def feasible(self,state,remaining,check):
        # Each original step belongs to at most one component. Exact
        # component suffix minima add, not a Cartesian profile product.
        for factors,_,_,p in self.components:
            check();d=p.distance(tuple(state[i] for i in factors),remaining,check)
            if d==inf:return False
            remaining-=d
        return True


def _suffix_profiles(alphabet,target,maximum,storage):
    check=storage.check
    root=_seed(alphabet,target,True,check);_retain_profile(storage,root)
    queue=deque([root]);depths={root:0};dominance=_ProfileDominance(len(alphabet.shared),storage)
    progress=ProofProgress(check);work=0;footprint=getsizeof(depths)
    while queue:
        check();p=queue.popleft();d=depths[p]
        if d>=maximum:continue
        for g in alphabet.shared:
            check();child=_child(alphabet,p,g,True,maximum-d-1,check);work+=1
            if child is None or child in depths:continue
            if _dominates(root,child,d+1,check) or dominance.dominates(p,child,d+1,depths):continue
            _retain_profile(storage,child);depths[child]=d+1;queue.append(child)
            current=getsizeof(depths)
            if current!=footprint:storage.refresh();footprint=current
        progress.advance(len(alphabet.shared),len(queue)*len(alphabet.shared))
    return _SuffixProfiles(tuple((d,p) for p,d in depths.items()),work)


@dataclass(frozen=True)
class FittingSharedNearest:
    witness:object
    facts:dict
    backend="analytic_fitting_shared_path"
    def nearest(self,targets,check):
        check()
        if self.witness is not None and self.witness[1:3] not in targets:
            raise RuntimeError("FITTING_SHARED_TARGET_MISMATCH")
        return self.witness
    def evidence(self):return dict(self.facts)


@dataclass(frozen=True)
class FittingSharedWindow:
    proof:FittingSharedNearest
    alphabet:object
    targets:tuple
    facts:dict
    exact_count:int|None=None
    backend="analytic_fitting_shared_window"

    @property
    def count(self):return self.exact_count

    def evidence(self):return dict(self.facts)

    def candidates(self,length,check):
        if self.proof.witness is None:return
        alphabet=self.alphabet;root=(0,)*len(alphabet.sizes)
        for idx,target,profile in self.targets:
            check()
            if not profile.feasible(root,length,check):continue
            if length==0:
                if target==root:yield (),idx
                continue
            def choices(state,left):
                for move,aliases in zip(alphabet.moves,alphabet.aliases):
                    check();child=tuple(m[x] for m,x in zip(move,state))
                    if left==1:
                        allowed=child==target
                    else:allowed=profile.feasible(child,left-1,check)
                    if allowed:
                        for label in aliases:yield label,child
            stack=[choices(root,length)];word=[]
            while stack:
                check();item=next(stack[-1],None)
                if item is None:
                    stack.pop()
                    if word:word.pop()
                    continue
                label,child=item;left=length-len(stack)
                if not left:yield tuple(word+[label]),idx
                else:word.append(label);stack.append(choices(child,left))


@optional_proof
def compile_fitting_shared_paths(graph,targets,check=None,*,extra=None,require_hidden=True,
                                 require_private=False,output_bounded=False,require_group_gain=False):
    storage=ProofStorage(check);check=storage.check
    model=compile_fitting_maps(graph,check,storage=storage,paths=True,require_hidden=require_hidden,
                               require_private=require_private)
    if model is None:return None
    alphabet=_Alphabet.from_model(model,storage,need_reverse=extra is not None)
    if alphabet is None:return None
    if require_private:
        # If every private map commutes with all shared maps, the
        # existing commutation quotient can normalize the interleaving
        # and may provide an exact word histogram before output.
        # Prioritize the new min-plus route only when an actual local
        # noncommutation witness shows private/shared order matters.
        witnessed=False
        for i,private in enumerate(alphabet.private):
            for g in private:
                a=alphabet.moves[g][i]
                for h in alphabet.shared:
                    check();b=alphabet.moves[h][i]
                    if any(a[b[x]]!=b[a[x]] for x in range(len(a))):
                        witnessed=True;break
                if witnessed:break
            if witnessed:break
        if not witnessed:return None
    components=_component_alphabets(alphabet,check)
    if require_group_gain:
        # A private-only closure gives an actual Cartesian reachable
        # lower bound within each connected group. If that exceeds the
        # total local catalogue rows, materializing that group would
        # require more vertex records than the hidden-factor proof.
        # This priority is for the exact window-count offer, not a
        # universal timing dominance claim.
        if len(components)<2:return None
        gain=False
        for _,sub in components:
            check()
            p=_seed(sub,(0,)*len(sub.sizes),False,check)
            if prod(sum(x!=inf for x in row) for row in p)>sum(sub.sizes):
                gain=True;break
        if not gain:return None
    indices=[]
    for rows in model.states:
        check();storage.retain(len(rows)*(3*storage.pointer+storage.tuple_bytes(2)))
        indices.append({row:i for i,row in enumerate(rows)})
    eligible=[];seen=set();targets=tuple(sorted((i,tuple(t)) for i,t in targets))
    for idx,target in targets:
        check();codes=model.target_codes(target,indices,check)
        if codes is not None and codes not in seen:
            seen.add(codes);eligible.append((idx,target,codes))
    facts=dict(shared_path_method="invariant_local_min_plus_profiles",
               shared_path_factors=len(model.states),shared_path_local_states=sum(alphabet.sizes),
               shared_path_projected_targets=len(eligible),shared_path_requested_targets=len(targets),
               shared_path_private_labels=sum(map(len,alphabet.private)),
               shared_path_shared_map_classes=len(alphabet.shared),
               shared_path_hull_orders=list(model.hull_orders),shared_path_splits=list(model.splits))
    local_minima=None
    if not eligible:best=None
    elif len(components)==1:
        best,info=_nearest_profiles(alphabet,eligible,storage);facts.update(info)
    else:
        best,info,local_minima=_group_nearest(components,eligible,storage);facts.update(info)
    proof=FittingSharedNearest(best,facts)
    if extra is None:return proof
    if best is None:return FittingSharedWindow(proof,None,(),{"shared_window_count_status":"EXACT"},0)
    maximum=best[0]+extra
    if maximum>I64_MAX:return FittingSharedWindow(proof,None,(),{"shared_window_length_range":False})
    suffix=[];work=0;count=0;cache={};cache_hits=0
    for idx,_,codes in eligible:
        check();storage.refresh()
        if local_minima is None:
            p=_suffix_profiles(alphabet,codes,maximum,storage)
            work+=p.advances;count+=len(p.rows)
        else:
            minima=local_minima.get(codes)
            if minima is None or sum(minima)>maximum:continue
            parts=[]
            for k,(factors,sub) in enumerate(components):
                target=tuple(codes[i] for i in factors);key=(k,target)
                table=cache.get(key)
                if table is None:
                    table=_suffix_profiles(sub,target,maximum,storage)
                    storage.retain(getsizeof(key)+3*storage.pointer);cache[key]=table
                    work+=table.advances;count+=len(table.rows)
                else:cache_hits+=1
                parts.append((factors,sub,target,table))
            p=_GroupedSuffixProfiles(tuple(parts),minima)
        if not p.feasible((0,)*len(alphabet.sizes),maximum,check):continue
        suffix.append((idx,codes,p))
    if not suffix:raise RuntimeError("FITTING_SHARED_WINDOW_NEAREST")
    window_facts=dict(shared_window_reverse_profiles=count,shared_window_reverse_advances=work,
                      shared_window_target_count=len(suffix),shared_window_reverse_cache_hits=cache_hits)
    exact=None
    # Counting is optional evidence. Under a real output deadline do
    # not spend time needed by the already certified streaming route.
    if getattr(check,"remaining_seconds",None) is None:
        from .shared_schedule_counts import count_shared_window
        histogram,receipt=count_shared_window(alphabet,tuple(suffix),best[0],maximum,check,
                                               output_bounded=output_bounded)
        window_facts.update(receipt)
        if histogram is not None:
            exact=sum(n for _,n in histogram)
            window_facts["commuting_window_lengths"]=[dict(length=d,count=n) for d,n in histogram]
    else:window_facts["shared_window_count_status"]="DEFERRED_OUTPUT_DEADLINE"
    return FittingSharedWindow(proof,alphabet,tuple(suffix),window_facts,exact)
