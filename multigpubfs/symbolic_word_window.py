"""Exact labelled-word counts using normalized positive integer suffix diagrams.

For each fixed remaining length, pull a target indicator back under
all original labels. Edge multipliers share proportional suffix
functions without ever identifying distinct labelled words.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import gcd
from sys import getsizeof,getrecursionlimit
from .structural_storage import ProofUnavailable,ProofProgress

ZERO=(0,0);ONE=(1,1)


class _Weights:
    def __init__(self,rows,moves,storage,target_count,*,retain_support=False):
        self.rows=rows;self.moves=moves;self.storage=storage
        self.check=storage.check;self.width=len(rows)
        if 2*self.width>=getrecursionlimit():raise ProofUnavailable("SYMBOLIC_WEIGHT_DIMENSION")
        self.nodes=[None,None];self.support=[0,1];self.intern={}
        self.snodes=[None,None];self.scounts=[0,1];self.sindex={}
        self.sids=[0,1];self.sunions={}
        self.sum_cache={};self.pull_cache={};self.volume_cache={}
        self.actions=[None];self.bijective=[True];self.action_index={};self.label_actions=[]
        self.work=0;self.direct=0
        # Actual finite input geometry and compulsory target rows.
        self.setup=sum(len(m) for a in moves for m in a)+target_count*self.width
        self.limit=self.setup
        self.pulls=self.sums=self.volume_calls=0
        for move in moves:
            suffix=0
            for local in reversed(move):
                self.check();self.add(len(local))
                key=local,suffix
                j=self.action_index.get(key)
                if j is None:
                    inverse=[[] for _ in local]
                    for v,y in enumerate(local):inverse[y].append(v)
                    fibers=tuple(tuple(x) for x in inverse)
                    j=len(self.actions)
                    self.storage.retain(getsizeof(key)+getsizeof(fibers)+sum(map(getsizeof,fibers))+5*self.storage.pointer)
                    self.action_index[key]=j
                    self.actions.append((fibers,suffix))
                    self.bijective.append(self.bijective[suffix] and all(len(x)==1 for x in fibers))
                suffix=j
            self.label_actions.append(suffix)
        self.use_support=retain_support or not all(self.bijective[a] for a in self.label_actions)

    def add(self,n=1):
        self.work+=n
        if self.work>self.limit:raise ProofUnavailable("SYMBOLIC_WEIGHT_WORK_LEASE")

    def snode(self,level,edges):
        edges=tuple((v,u) for v,u in edges if u)
        if not edges:return 0
        key=level,edges
        j=self.sindex.get(key)
        if j is None:
            self.add(len(edges));j=len(self.snodes)
            count=sum(self.scounts[u] for _,u in edges)
            self.storage.retain(getsizeof(key)+getsizeof(edges)+sum(map(getsizeof,edges))
                                +getsizeof(count)+5*self.storage.pointer)
            self.snodes.append(key);self.scounts.append(count);self.sindex[key]=j
        return j

    def sunion(self,a,b):
        if not a or a==b:return b
        if not b:return a
        key=(a,b) if a<b else (b,a)
        old=self.sunions.get(key)
        if old is not None:return old
        self.check();self.add()
        level,A=self.snodes[a];other,B=self.snodes[b]
        if level!=other:raise RuntimeError("SYMBOLIC_SUPPORT_LEVEL")
        by=dict(A)
        for v,u in B:
            self.check();self.add();by[v]=self.sunion(by.get(v,0),u)
        j=self.snode(level,sorted(by.items()))
        self.storage.retain(getsizeof(key)+3*self.storage.pointer);self.sunions[key]=j
        return j

    def node(self,level,edges):
        check=self.check;check()
        edges=tuple((v,a,u) for v,(a,u) in edges if a)
        if not edges:return ZERO
        self.add(len(edges))
        scale=gcd(*(a for _,a,_ in edges))
        key=(level,tuple((v,a//scale,u) for v,a,u in edges))
        j=self.intern.get(key)
        if j is None:
            j=len(self.nodes);count=sum(self.support[u] for _,_,u in key[1])
            self.storage.retain(getsizeof(key)+getsizeof(key[1])+sum(
                getsizeof(e)+getsizeof(e[1]) for e in key[1])+getsizeof(count)+5*self.storage.pointer)
            if self.use_support:
                sid=self.snode(level,((v,self.sids[u]) for v,_,u in key[1]))
                if self.scounts[sid]!=count:raise RuntimeError("SYMBOLIC_SUPPORT_COUNT")
                self.sids.append(sid)
            self.intern[key]=j;self.nodes.append(key);self.support.append(count)
        return scale,j

    def indicator(self,states):
        current={x:ONE for x in states}
        for level in range(self.width-1,-1,-1):
            self.check();groups=defaultdict(list)
            for x,ref in current.items():
                self.check();prefix=x[:-1]
                if prefix not in groups:
                    self.storage.retain(getsizeof(prefix)+getsizeof([])+3*self.storage.pointer)
                groups[prefix].append((x[-1],ref))
                self.storage.retain(self.storage.tuple_bytes(2)+self.storage.pointer)
            current={x:self.node(level,sorted(e)) for x,e in groups.items()}
            self.storage.refresh()
        return current.get((),ZERO)

    def sum_refs(self,refs):
        totals={}
        for a,u in refs:
            if a:
                self.check();self.add()
                if u not in totals:self.storage.retain(3*self.storage.pointer+getsizeof(a))
                else:self.storage.retain(max(0,getsizeof(totals[u]+a)-getsizeof(totals[u])))
                totals[u]=totals.get(u,0)+a
        if not totals:return ZERO
        if len(totals)==1:
            u,a=next(iter(totals.items()));return a,u
        scale=gcd(*totals.values())
        key=tuple(sorted((u,a//scale) for u,a in totals.items()))
        cached=self.sum_cache.get(key)
        if cached is not None:return scale*cached[0],cached[1]
        self.check();self.add();self.sums+=1
        level=self.nodes[key[0][0]][0];children=defaultdict(list)
        for u,a in key:
            self.check();lev,edges=self.nodes[u]
            if lev!=level:raise RuntimeError("SYMBOLIC_WEIGHT_LEVEL")
            for v,b,w in edges:
                self.check();self.add()
                coeff=a*b
                self.storage.retain(self.storage.tuple_bytes(2)+getsizeof(coeff)+self.storage.pointer)
                children[v].append((coeff,w))
        ref=self.node(level,((v,self.sum_refs(rr)) for v,rr in sorted(children.items())))
        self.storage.retain(getsizeof(key)+sum(getsizeof(x)+getsizeof(x[1]) for x in key)
                            +getsizeof(ref)+getsizeof(ref[0])+3*self.storage.pointer)
        self.sum_cache[key]=ref
        return scale*ref[0],ref[1]

    def volume(self,u,action):
        """Exact support size; reuse all equal supports across weights."""
        if self.bijective[action]:return self.support[u]
        return self._volume(self.sids[u],action)

    def _volume(self,u,action):
        if u<2:return u
        if self.bijective[action]:return self.scounts[u]
        key=u,action
        old=self.volume_cache.get(key)
        if old is not None:return old
        self.check();self.add();self.volume_calls+=1
        level,edges=self.snodes[u];fibers,suffix=self.actions[action]
        n=0
        for v,w in edges:
            self.check();self.add()
            if fibers[v]:n+=len(fibers[v])*self._volume(w,suffix)
        self.storage.retain(getsizeof(key)+getsizeof(n)+3*self.storage.pointer)
        self.volume_cache[key]=n
        return n

    def pull(self,u,action):
        if u==0:return ZERO
        if u==1:return ONE
        key=u,action
        old=self.pull_cache.get(key)
        if old is not None:return old
        self.check();self.add();self.pulls+=1
        level,edges=self.nodes[u];fibers,suffix=self.actions[action]
        children=[]
        for v,a,w in edges:
            self.check();self.add()
            if not fibers[v]:continue
            b,z=self.pull(w,suffix)
            if not b:continue
            for x in fibers[v]:
                self.check();self.add()
                self.storage.retain(self.storage.tuple_bytes(2)+self.storage.pointer)
                children.append((x,(a*b,z)))
        ref=self.node(level,sorted(children))
        self.storage.retain(getsizeof(key)+getsizeof(ref)+getsizeof(ref[0])+3*self.storage.pointer)
        self.pull_cache[key]=ref
        return ref

    def evaluate(self,ref,state,check=None,*,account=False):
        check=self.check if check is None else check
        scale,u=ref
        for v in state:
            check()
            if not scale:return 0
            for value,a,w in self.nodes[u][1]:
                if account:self.add()
                if value==v:scale*=a;u=w;break
                if value>v:return 0
            else:return 0
        if u!=1 and scale:raise RuntimeError("SYMBOLIC_WEIGHT_TERMINAL")
        return scale

    def positive(self,ref,state,check):
        """Output continuation needs support, not huge integer products."""
        scale,u=ref
        if not scale:return False
        for v in state:
            check()
            for value,_,w in self.nodes[u][1]:
                if value==v:u=w;break
                if value>v:return False
            else:return False
        return u==1

    def compact(self,roots):
        check=self.check
        reachable={u for a,u in roots if a and u>1};todo=list(reachable)
        self.storage.fits(len(self.nodes)*(3*self.storage.pointer+getsizeof(1)))
        for u in todo:
            check();_,edges=self.nodes[u];self.add(1+len(edges))
            for _,_,v in edges:
                if v>1 and v not in reachable:
                    reachable.add(v);todo.append(v)
        remap={0:0,1:1};nodes=[None,None];support=[0,1]
        for u in sorted(reachable):
            check();level,edges=self.nodes[u];self.add(1+len(edges))
            new=level,tuple((v,a,remap[w]) for v,a,w in edges)
            self.storage.retain(getsizeof(new)+getsizeof(new[1])+sum(map(getsizeof,new[1]))
                                +4*self.storage.pointer)
            remap[u]=len(nodes);nodes.append(new);support.append(self.support[u])
        result=tuple((a,remap[u]) for a,u in roots)
        self.nodes=nodes;self.support=support
        return result

    def step(self,ref,aliases):
        a,u=ref
        if not a:return ZERO
        contributions=[]
        # Volume acquisition is a small extra input-local pass plus
        # already witnessed explicit reverse contributions. It is not
        # powered by an assumed total graph or word count.
        # A certified bijective action has exactly the original
        # support cardinality. Fund all such contributions before
        # building any weights and do not repeat a volume traversal.
        self.direct+=sum(self.bijective[a] for a in self.label_actions)*self.support[u]*self.width
        self.limit=self.setup+self.direct
        for action in self.label_actions:
            self.check()
            n=self.volume(u,action)
            if not self.bijective[action]:
                self.direct+=n*self.width
                self.limit=self.setup+self.direct
            b,v=self.pull(u,action)
            if self.support[v]!=n:raise RuntimeError("SYMBOLIC_WEIGHT_VOLUME")
            contributions.append((a*b,v))
        return self.sum_refs((b*len(labels),v) for (b,v),labels in zip(contributions,aliases))


@dataclass
class SymbolicWordWindow:
    proof: object
    diagram: object
    roots: tuple
    targets: dict
    moves: tuple
    aliases: tuple
    exact_count: int | None
    facts: dict
    backend="analytic_symbolic_product_window"

    @property
    def count(self):return self.exact_count

    def evidence(self):return dict(self.facts)

    def candidates(self,length,check):
        if self.diagram is None or not 0<=length<len(self.roots):return
        d=self.diagram;root=(0,)*len(d.rows)
        def choices(state,left):
            for move,labels in zip(self.moves,self.aliases):
                check()
                child=tuple(m[v] for m,v in zip(move,state))
                if d.positive(self.roots[left-1],child,check):
                    for label in labels:yield label,child
        if not length:
            if root in self.targets:yield (),self.targets[root]
            return
        stack=[choices(root,length)];word=[]
        while stack:
            check();item=next(stack[-1],None)
            if item is None:
                stack.pop()
                if word:word.pop()
                continue
            label,child=item;left=length-len(stack)
            if not left:
                idx=self.targets.get(child)
                if idx is None:raise RuntimeError("SYMBOLIC_WINDOW_TARGET")
                yield tuple(word+[label]),idx
            else:
                word.append(label);stack.append(choices(child,left))


class StabilizerWordWindow(SymbolicWordWindow):
    backend="analytic_reversible_tuple_stabilizer_window"


def _backward_single(w,roots,moves,aliases,target,storage):
    """Prove single-target minimum or exact absence without forward BFS.

    Support union is the cumulative reverse reachability set. A
    fixed point before the root appears excludes all later lengths.
    """
    check=storage.check
    root=(0,)*len(w.rows);seen=0
    while True:
        check();depth=len(roots)-1;ref=roots[-1]
        if w.evaluate(ref,root,account=True):
            return depth
        joined=w.sunion(seen,w.sids[ref[1]])
        if joined==seen:return None
        seen=joined
        ref=w.step(ref,aliases)
        storage.retain(storage.pointer+getsizeof(ref)+getsizeof(ref[0]))
        roots.append(ref);storage.refresh()

def compile_symbolic_word_window(rows,moves,labels,aliases,identity_labels,eligible,facts,extra,storage):
    from .symbolic_joined_layers import symbolic_nearest
    from .commuting_nearest import SymbolicNearest, StabilizerNearest
    from .graph_definition import I64_MAX
    check=storage.check
    try:
        targets={}
        for idx,target,codes in sorted(eligible):
            check();targets.setdefault(codes,(idx,target))
        base_moves=tuple(moves);base_aliases=tuple(aliases)
        if identity_labels:
            moves=base_moves+(tuple(tuple(range(len(r))) for r in rows),)
            aliases=base_aliases+(tuple(identity_labels),)
        facts=dict(facts);roots=None;w=None;info={}
        # The ordinary forward proof remains preferred: on a paired
        # reversible control, materializing reverse support unions
        # made a combined backward-first proposal slower despite
        # slightly fewer counted operations. Try it only after an
        # actual forward proof refusal, without guessing a rate.
        from time import perf_counter
        started=perf_counter()
        nearest=symbolic_nearest(rows,base_moves,labels,eligible,storage)
        if nearest is not None:
            best,info=nearest;facts.update(info)
        elif len(targets)==1:
            facts["symbolic_forward_declined_seconds"]=perf_counter()-started
            storage.refresh();started=perf_counter()
            w=_Weights(rows,moves,storage,1,retain_support=True)
            w.limit+=len(rows)+sum(len(m) for a in moves for m in a);w.setup=w.limit
            roots=[w.indicator(targets)]
            codes,(idx,target)=next(iter(targets.items()))
            minimum=_backward_single(w,roots,moves,aliases,codes,storage)
            if minimum is None:
                if w.work>=w.direct:return None
                proof=SymbolicNearest(None,dict(facts,commuting_path_method="symbolic_backward_support_fixed_point"))
                return SymbolicWordWindow(proof,None,(),{},(),(),0,{})
            state=(0,)*len(rows);word=[]
            for left in range(minimum,0,-1):
                check()
                for m,a in zip(moves,aliases):
                    child=tuple(t[v] for t,v in zip(m,state))
                    w.add(len(rows))
                    if w.evaluate(roots[left-1],child,account=True):
                        state=child;word.append(a[0]);break
                else:raise RuntimeError("SYMBOLIC_BACKWARD_WITNESS")
            if state!=codes:raise RuntimeError("SYMBOLIC_BACKWARD_TARGET")
            best=(minimum,idx,target,tuple(word))
            facts.update(commuting_path_method="symbolic_backward_weighted_nearest",
                         symbolic_backward_nearest_seconds=perf_counter()-started)
        else:return None
        cls=StabilizerNearest if info.get("commuting_path_method")=="reversible_tuple_stabilizer_exclusion" else SymbolicNearest
        proof=cls(best,facts)
        if best is None:
            window_cls=StabilizerWordWindow if cls is StabilizerNearest else SymbolicWordWindow
            return window_cls(proof,None,(),{},(),(),0,{})
        minimum=best[0];maximum=minimum+extra
        if maximum>I64_MAX:
            return SymbolicWordWindow(proof,None,(),{},(),(),None,{"commuting_window_length_range":False})
        targets={codes:idx for codes,(idx,_) in targets.items()}
        storage.fits((maximum+1)*(storage.pointer+storage.tuple_bytes(2)))
        if roots is None:
            w=_Weights(rows,moves,storage,len(targets))
            w.limit+=len(targets)*len(rows)+sum(len(m) for a in moves for m in a)
            w.setup=w.limit;roots=[w.indicator(targets)]
        root=(0,)*len(rows)
        hist={}
        progress=ProofProgress(check)
        for depth in range(maximum+1):
            check()
            if depth>=len(roots):roots.append(w.step(roots[-1],aliases))
            n=w.evaluate(roots[depth],root,account=True)
            if n:
                if depth<minimum:raise RuntimeError("SYMBOLIC_WORD_NEAREST")
                hist[depth]=n
            storage.retain(storage.pointer+getsizeof(roots[-1])+getsizeof(roots[-1][0])+getsizeof(n))
            storage.refresh()
            progress.advance(1,maximum-depth)
        if not hist or min(hist)!=minimum:raise RuntimeError("SYMBOLIC_WORD_DISTANCE")
        if w.work>=w.direct and maximum>0:return None
        total=sum(hist.values())
        evidence=dict(commuting_window_components=len(rows),
                      commuting_window_identity_labels=len(identity_labels),
                      commuting_window_lengths=[{"length":d,"count":n} for d,n in sorted(hist.items())],
                      symbolic_word_nodes=len(w.nodes)-2,
                      symbolic_word_pulls=w.pulls,symbolic_word_sums=w.sums,
                      symbolic_word_volume_calls=w.volume_calls,
                      symbolic_word_support_nodes=len(w.snodes)-2,
                      symbolic_word_explicit_reverse_geometry=w.direct)
        # Immutable queries only need weighted nodes and root functions.
        w.intern.clear();w.sum_cache.clear();w.pull_cache.clear();w.volume_cache.clear()
        w.actions.clear();w.bijective.clear();w.action_index.clear();w.label_actions.clear();w.moves=()
        w.snodes.clear();w.scounts.clear();w.sindex.clear();w.sids.clear();w.sunions.clear()
        storage.refresh()
        if w.work+len(w.nodes)-2<w.direct:
            w.limit=w.direct-1;w.add(len(w.nodes)-2)
            cap=2*sum(1+len(w.nodes[u][1]) for u in range(2,len(w.nodes)))
            if w.work+cap<w.direct:
                try:roots=w.compact(roots)
                except (ProofUnavailable,MemoryError):pass
        if w.work>=w.direct and maximum>0:return None
        evidence.update(symbolic_word_retained_nodes=len(w.nodes)-2,
                        symbolic_word_accounted_geometry=w.work,
                        symbolic_word_full_candidate_geometry=w.work+info.get("symbolic_path_accounted_geometry",0),
                        symbolic_word_explicit_combined_geometry=w.direct+info.get("symbolic_path_explicit_forward_geometry",0))
        return SymbolicWordWindow(proof,w,tuple(roots),targets,moves,aliases,total,evidence)
    except (ProofUnavailable,MemoryError,RecursionError):return None
