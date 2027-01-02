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


def _nearest_profiles(alphabet,eligible,storage):
    check=storage.check
    # Every shortest global walk is simple; the product of actual
    # local orbit sizes is a certified upper bound on its length+1.
    cap=prod(alphabet.sizes)-1
    root=_seed(alphabet,(0,)*len(alphabet.sizes),False,check)
    queue=deque([root]);depths={root:0};parents={};best=None;best_profile=None
    _retain_profile(storage,root)
    dominance=_ProfileDominance(len(alphabet.shared),storage)
    progress=ProofProgress(check);work=0;footprint=getsizeof(depths)+getsizeof(parents)
    while queue:
        check();p=queue.popleft();depth=depths[p]
        if depth>cap:continue
        for idx,target,codes in eligible:
            check();d=_cost(p,codes,depth,cap)
            if d!=inf and (best is None or (d,idx)<best[:2]):
                best=d,idx,target,codes;best_profile=p;cap=d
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
    if best is None:return None,facts
    shared=[]
    while best_profile!=root:
        check();best_profile,g=parents[best_profile];shared.append(g)
    shared.reverse()
    distance,idx,target,codes=best
    storage.fits(storage.tuple_bytes(distance)+distance*storage.pointer)
    word=_witness(alphabet,tuple(shared),codes,storage)
    if len(word)!=distance:raise RuntimeError("FITTING_SHARED_WITNESS_DISTANCE")
    facts["shared_witness_events"]=len(shared)
    return (distance,idx,target,word),facts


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
    def feasible(self,state,remaining,check):
        for depth,p in self.rows:
            check()
            if depth>remaining:break
            if _cost(p,state,depth,remaining)!=inf:return True
        return False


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
                                 require_private=False,output_bounded=False):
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
    if not eligible:best=None
    else:
        best,info=_nearest_profiles(alphabet,eligible,storage);facts.update(info)
    proof=FittingSharedNearest(best,facts)
    if extra is None:return proof
    if best is None:return FittingSharedWindow(proof,None,(),{"shared_window_count_status":"EXACT"},0)
    maximum=best[0]+extra
    if maximum>I64_MAX:return FittingSharedWindow(proof,None,(),{"shared_window_length_range":False})
    suffix=[];work=0;count=0
    for idx,_,codes in eligible:
        check();storage.refresh();p=_suffix_profiles(alphabet,codes,maximum,storage)
        if not p.feasible((0,)*len(alphabet.sizes),maximum,check):continue
        suffix.append((idx,codes,p));work+=p.advances;count+=len(p.rows)
    if not suffix:raise RuntimeError("FITTING_SHARED_WINDOW_NEAREST")
    window_facts=dict(shared_window_reverse_profiles=count,shared_window_reverse_advances=work,
                      shared_window_target_count=len(suffix))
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
