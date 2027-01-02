"""Exact finite product-map BFS with shared multi-valued decision diagrams.

A node denotes a set of suffix tuples at one fixed coordinate level.
Noninjective images union all colliding suffixes; visited subtraction
is exact. No commutation or inverse assumption.
"""
from collections import defaultdict
from sys import getsizeof
from math import prod
from .structural_storage import ProofUnavailable,ProofProgress


class _Diagram:
    def __init__(self,rows,moves,storage):
        self.rows=rows;self.moves=moves;self.storage=storage
        self.width=len(rows);self.check=storage.check
        self.nodes=[None,None];self.counts=[0,1];self.intern={}
        self.unions={};self.multiunions={};self.diffs={};self.images={}
        self.work=0;self.limit=sum(len(m) for a in moves for m in a)
        # Suffix action interning shares exact equal future map programs.
        self.actions=[None];self.action_index={};self.label_actions=[]
        self.image_cache_hits=0;self.apply_calls=0;self.extend=None
        for move in moves:
            suffix=0
            for local in reversed(move):
                self.check();self.add(len(local))
                key=local,suffix
                j=self.action_index.get(key)
                if j is None:
                    j=len(self.actions)
                    storage.retain(getsizeof(key)+getsizeof(j)+4*storage.pointer)
                    self.action_index[key]=j;self.actions.append(key)
                suffix=j
            self.label_actions.append(suffix)

    def add(self,n=1):
        self.work+=n
        if self.work>self.limit:
            if self.extend is not None:
                more=self.extend(self.work)
                if more is not None:self.limit=max(self.limit,more)
            if self.work>self.limit:raise ProofUnavailable("SYMBOLIC_IMAGE_WORK_LEASE")

    def node(self,level,edges):
        self.check()
        edges=tuple((v,c) for v,c in edges if c)
        if not edges:return 0
        self.add(len(edges))
        key=level,edges
        j=self.intern.get(key)
        if j is not None:return j
        count=sum(self.counts[c] for _,c in edges)
        j=len(self.nodes)
        self.storage.retain(getsizeof(key)+getsizeof(edges)+sum(map(getsizeof,edges))
                            +getsizeof(count)+getsizeof(j)+5*self.storage.pointer)
        self.nodes.append(key);self.counts.append(count);self.intern[key]=j
        return j

    def binary(self,a,b,difference=False):
        if difference:
            if not a or a==b:return 0
            if not b:return a
            memo=self.diffs;key=a,b
        else:
            if not a or a==b:return b
            if not b:return a
            memo=self.unions;key=(a,b) if a<b else (b,a)
        old=memo.get(key)
        if old is not None:return old
        self.check();self.add()
        level,A=self.nodes[a];other,B=self.nodes[b]
        if level!=other:raise RuntimeError("SYMBOLIC_NODE_LEVEL")
        i=j=0;edges=[]
        while i<len(A) or j<len(B):
            self.check();self.add()
            if j==len(B) or i<len(A) and A[i][0]<B[j][0]:
                edges.append(A[i]);i+=1
            elif i==len(A) or B[j][0]<A[i][0]:
                if not difference:edges.append(B[j])
                j+=1
            else:
                v,x=A[i];y=B[j][1]
                edges.append((v,self.binary(x,y,difference)));i+=1;j+=1
        result=self.node(level,edges)
        self.storage.retain(getsizeof(key)+3*self.storage.pointer)
        memo[key]=result
        return result

    def multiunion(self,nodes):
        key=tuple(sorted(set(nodes)-{0}))
        if len(key)<2:return key[0] if key else 0
        old=self.multiunions.get(key)
        if old is not None:return old
        self.check();self.add()
        level=self.nodes[key[0]][0];by_value=defaultdict(set)
        for u in key:
            check_level,edges=self.nodes[u]
            if check_level!=level:raise RuntimeError("SYMBOLIC_NODE_LEVEL")
            for v,c in edges:
                self.check();self.add()
                if c not in by_value[v]:
                    self.storage.retain(3*self.storage.pointer)
                    by_value[v].add(c)
        result=self.node(level,((v,self.multiunion(c)) for v,c in sorted(by_value.items())))
        self.storage.retain(getsizeof(key)+3*self.storage.pointer)
        self.multiunions[key]=result
        return result

    def image(self,node,action):
        if node<2:return node
        key=node,action
        old=self.images.get(key)
        if old is not None:self.image_cache_hits+=1;return old
        self.check();self.add();self.apply_calls+=1
        level,edges=self.nodes[node];local,suffix=self.actions[action]
        children=defaultdict(set)
        for v,c in edges:
            self.check();self.add()
            y=local[v];z=self.image(c,suffix)
            if z not in children[y]:
                self.storage.retain(3*self.storage.pointer);children[y].add(z)
        result=self.node(level,((v,self.multiunion(nodes)) for v,nodes in sorted(children.items())))
        self.storage.retain(getsizeof(key)+3*self.storage.pointer)
        self.images[key]=result
        return result

    def root(self):
        self.limit+=self.width
        node=1
        for i in range(self.width-1,-1,-1):node=self.node(i,((0,node),))
        return node

    def from_states(self,states):
        # Bottom-up exact trie reduction, one scan of actual rows.
        current={x:1 for x in states}
        for level in range(self.width-1,-1,-1):
            self.check();groups=defaultdict(list)
            for x,child in current.items():
                self.check();self.add()
                prefix=x[:-1]
                if prefix not in groups:
                    self.storage.retain(getsizeof(prefix)+getsizeof([])+3*self.storage.pointer)
                self.storage.retain(self.storage.tuple_bytes(2)+self.storage.pointer)
                groups[prefix].append((x[-1],child))
            current={x:self.node(level,sorted(edges)) for x,edges in groups.items()}
            self.storage.refresh()
        return current.get((),0)

    def contains(self,node,state):
        for v in state:
            if not node:return False
            self.check()
            for x,c in self.nodes[node][1]:
                self.add()
                if x==v:node=c;break
                if x>v:return False
            else:return False
        return node==1

    def find_preimage(self,node,move,target):
        """Choose an actual predecessor satisfying every local fiber."""
        dead=set()
        def visit(u):
            if u==1:return ()
            if not u or u in dead:return None
            self.check();level,edges=self.nodes[u]
            for v,c in edges:
                self.check();self.add()
                if move[level][v]==target[level]:
                    suffix=visit(c)
                    if suffix is not None:return (v,)+suffix
            self.storage.retain(3*self.storage.pointer);dead.add(u)
            return None
        return visit(node)

    def compact(self,layers):
        check=self.check
        reachable=set(layers);todo=list(layers)
        self.storage.fits(len(self.nodes)*(3*self.storage.pointer+getsizeof(1)))
        for u in todo:
            check();level,edges=self.nodes[u]
            self.add(1+len(edges))
            for _,v in edges:
                if v>1 and v not in reachable:
                    reachable.add(v);todo.append(v)
        # Bottom-up IDs ensure every mapped child already exists.
        remap={0:0,1:1};nodes=[None,None];counts=[0,1]
        for u in sorted(reachable):
            check();level,edges=self.nodes[u]
            self.add(1+len(edges))
            key=level,tuple((v,remap[c]) for v,c in edges)
            self.storage.retain(getsizeof(key)+getsizeof(key[1])+sum(map(getsizeof,key[1]))
                                +getsizeof(self.counts[u])+4*self.storage.pointer)
            remap[u]=len(nodes);nodes.append(key);counts.append(self.counts[u])
        roots=tuple(remap[u] for u in layers)
        self.nodes=nodes;self.counts=counts
        return roots

    def iter_states(self,node):
        stack=[iter(self.nodes[node][1])];prefix=[]
        while stack:
            item=next(stack[-1],None)
            if item is None:
                stack.pop()
                if prefix:prefix.pop()
                continue
            v,c=item
            if c==1:yield tuple(prefix+[v])
            else:
                prefix.append(v);stack.append(iter(self.nodes[c][1]))



class _ProjectionFloor:
    """Resumable cheaper projection, used only on an actual work deficit.

    Distinct projected reachable states witness at least as many
    full states. The projection's own map reads are deducted. Its
    speculative acquisition lease is the actual local input geometry,
    not an assumed graph size or timing.
    """
    def __init__(self,rows,moves,storage,lease):
        self.rows=rows;self.moves=moves;self.storage=storage
        self.check=storage.check;self.lease=lease;self.reads=0
        self.unit=len(rows)*len(moves)
        self.order=sorted(range(len(rows)),key=lambda f:(-len(rows[f]),f))
        self.k=0;self.gross_floor=0;self.seen=None
        self.subsets=0;self.max_witnesses=0
    def _next(self,required):
        capacity=prod(len(self.rows[f]) for f in self.order[:self.k])
        while self.k<len(self.rows)-1 and (self.k==0 or capacity*self.unit<required+self.reads):
            self.k+=1;capacity*=len(self.rows[self.order[self.k-1]])
        if not self.k or self.k>=len(self.rows) or capacity*self.unit<required+self.reads:return False
        subset=self.order[:self.k]
        self.projected=tuple(tuple(m[f] for f in subset) for m in self.moves)
        root=(0,)*self.k
        self.seen={root};self.todo=[root];self.parent=self.label=0
        self.subsets+=1
        self.storage.retain(getsizeof(root)+getsizeof(self.seen)+getsizeof(self.todo)
                            +len(self.moves)*self.storage.tuple_bytes(self.k))
        self.storage.refresh()
        return True
    @property
    def floor(self):return max(0,self.gross_floor-self.reads)
    def extend(self,required):
        check=self.check
        if self.floor>=required:return self.floor
        while self.reads<self.lease:
            check()
            if self.seen is None:
                if not self._next(required):return None
            while self.parent<len(self.todo):
                check()
                while self.label<len(self.projected):
                    check()
                    if self.reads+self.k>self.lease:return None
                    m=self.projected[self.label];self.label+=1
                    self.reads+=self.k
                    y=tuple(t[x] for t,x in zip(m,self.todo[self.parent]))
                    if y not in self.seen:
                        self.storage.retain(getsizeof(y)+3*self.storage.pointer)
                        self.seen.add(y);self.todo.append(y)
                        self.max_witnesses=max(self.max_witnesses,len(self.seen))
                    self.gross_floor=max(self.gross_floor,len(self.seen)*self.unit)
                    if self.floor>=required:return self.floor
                self.parent+=1;self.label=0
            # This projection is exhausted. A larger genuine projection
            # may distinguish more tuples; its earlier cost stays paid.
            if self.k>=len(self.rows)-1:return None
            self.k+=1;self.seen=None;self.todo=None;self.projected=None
            self.storage.refresh()
        return None


class SymbolicJoinedLayers:
    central_labels=0
    label_applications=0
    separator_peak_factors=0
    separator_peak_domain=0
    separator_profile_entries=0

    def __init__(self,diagram,layers,facts):
        self.diagram=diagram;self.layers=layers
        self.sizes=tuple(diagram.counts[u] for u in layers)
        self.domain=sum(self.sizes);self.cross_orbit=facts
        self.profile_distance_upper_bound=len(layers)-1
        self.profile_count=len(diagram.nodes)-2
        self.enumerated_states=0
        self.component_count=len(diagram.rows)
        self.component_states=sum(map(len,diagram.rows))
        self.component_applications=diagram.apply_calls
        self.core_states=self.profile_count
        self.exponent_transitions=diagram.work

    def layer_sizes(self):return self.sizes

    def iter_layer_states(self,depth):
        if 0<=depth<len(self.layers):
            for state in self.diagram.iter_states(self.layers[depth]):
                yield tuple(v for f,i in enumerate(state) for v in self.diagram.rows[f][i])


class _SymbolicWalk:
    def __init__(self,rows,moves,storage,first_images=None):
        f=len(rows);g=len(moves);self.check=check=storage.check
        self.storage=storage;self.moves=moves;self.unit=g*f
        from sys import getrecursionlimit
        if not f or not g or 2*f>=getrecursionlimit():
            raise ProofUnavailable("SYMBOLIC_DIMENSION")
        self.d=d=_Diagram(rows,moves,storage)
        root=(0,)*f
        storage.fits((g+1)*(storage.tuple_bytes(f)+3*storage.pointer))
        if first_images is None:
            first={root}
            for move in moves:
                check();first.add(tuple(m[0] for m in move))
        else:first=set(first_images)|{root}
        self.floor=len(first)*g*f
        setup=d.limit+g*f
        d.limit=setup+self.floor
        d.add(g*f)
        root_node=d.root();self.setup=setup+f
        first.discard(root)
        self.front=d.from_states(first) if first else 0
        self.visited=d.binary(root_node,self.front)
        self.layers=[root_node]+([self.front] if self.front else [])
        self.direct=g*f;self.peak=d.counts[self.front]
        self.projection=projection=_ProjectionFloor(rows,moves,storage,self.setup)
        d.extend=self._extend
        self.progress=ProofProgress(check)

    def _extend(self,required):
        value=self.projection.extend(required-self.setup)
        return None if value is None else self.setup+max(
            max(self.floor,self.direct)-self.projection.reads,value)

    def step(self):
        d=self.d;check=self.check;front=self.front
        if not front:return False
        check()
        self.direct+=d.counts[front]*self.unit
        d.limit=self.setup+max(max(self.floor,self.direct)-self.projection.reads,self.projection.floor)
        images=[];g=len(d.label_actions)
        for i,action in enumerate(d.label_actions):
            check();images.append(d.image(front,action));self.progress.advance(1,g-i-1)
        following=d.binary(d.multiunion(images),self.visited,True)
        self.front=following
        if not following:return False
        self.visited=d.binary(self.visited,following)
        self.layers.append(following)
        self.peak=max(self.peak,d.counts[following]);self.storage.refresh()
        return True


def compile_symbolic_joined_layers(rows,moves,storage):
    """Proposal must earn its local input and explicit-frontier geometry."""
    try:
        walk=_SymbolicWalk(rows,moves,storage)
        while walk.step():pass
        d=walk.d;layers=walk.layers;direct=walk.direct
        projection=walk.projection;peak=walk.peak;visited=walk.visited
        f=len(rows);g=len(moves)
        domain=sum(d.counts[u] for u in layers)
        if domain!=d.counts[visited] or direct!=domain*g*f:
            raise RuntimeError("SYMBOLIC_LAYER_COUNT")
        if d.work+projection.reads>=direct:return None
        d.extend=None
        facts=dict(method="symbolic_product_frontier",domain=domain,
                   symbolic_nodes=len(d.nodes)-2,symbolic_action_suffixes=len(d.actions)-1,
                   symbolic_image_calls=d.apply_calls,symbolic_image_cache_hits=d.image_cache_hits,
                   symbolic_union_entries=len(d.unions),symbolic_multiunion_entries=len(d.multiunions),
                   symbolic_difference_entries=len(d.diffs),symbolic_image_entries=len(d.images),
                   symbolic_projection_reads=projection.reads,symbolic_projection_witnesses=projection.max_witnesses,
                   symbolic_projection_subsets=projection.subsets,
                   explicit_map_read_geometry=direct,peak_frontier=peak)
        # Retain no acquisition caches in the immutable result.
        d.intern.clear();d.unions.clear();d.multiunions.clear();d.diffs.clear();d.images.clear()
        d.actions.clear();d.action_index.clear();d.label_actions.clear()
        storage.refresh()
        # Every allocated node and edge is an upper bound for work of
        # the two compacting passes. Do not buy optional compaction
        # where even this conservative price would consume the gain.
        if d.work+projection.reads+len(d.nodes)-2<direct:
            d.limit=direct-projection.reads-1
            d.add(len(d.nodes)-2)
            compact_cap=2*sum(1+len(d.nodes[u][1]) for u in range(2,len(d.nodes)))
            if d.work+projection.reads+compact_cap<direct:
                try:layers=d.compact(layers)
                except (ProofUnavailable,MemoryError):pass
        d.moves=()
        if d.work+projection.reads>=direct:return None
        facts.update(symbolic_retained_nodes=len(d.nodes)-2,
                     accounted_candidate_geometry=d.work+projection.reads)
        return SymbolicJoinedLayers(d,tuple(layers),facts)
    except (ProofUnavailable,MemoryError,RecursionError):
        return None



def _symbolic_nearest_forward(rows,moves,labels,eligible,storage,receipt):
    """Exact target stop and original-label preimage witness."""
    walk=None;initial=1
    try:
        if not eligible:return (None,{"symbolic_target_method":"outside_local_catalogue"})
        eligible=tuple(sorted(eligible));check=storage.check;root=(0,)*len(rows)
        for idx,target,codes in eligible:
            if codes==root:return (0,idx,target,()),{"commuting_path_method":"root"}
        storage.fits((len(moves)+1)*(storage.tuple_bytes(len(rows))+3*storage.pointer))
        images={}
        for label,move in zip(labels,moves):
            check();images.setdefault(tuple(m[0] for m in move),label)
        for idx,target,codes in eligible:
            if codes in images:
                return (1,idx,target,(images[codes],)),dict(
                    commuting_path_method="direct_local_target_neighbors",
                    symbolic_path_accounted_geometry=len(rows)*len(moves),
                    symbolic_path_explicit_forward_geometry=len(rows)*len(moves))
        initial=len(set(images)|{root})
        walk=_SymbolicWalk(rows,moves,storage,first_images=images)
        del images
        d=walk.d;best=None
        while best is None and walk.step():
            for idx,target,codes in eligible:
                check()
                if d.contains(walk.front,codes):
                    best=(len(walk.layers)-1,idx,target,codes);break
        d.extend=None
        if best is not None:
            distance,idx,target,codes=best
            if d.work+walk.projection.reads>=walk.direct:return None
            d.limit=walk.direct-walk.projection.reads-1
            reverse=[];state=codes
            for depth in range(distance,0,-1):
                check()
                for label,move in zip(labels,moves):
                    prior=d.find_preimage(walk.layers[depth-1],move,state)
                    if prior is not None:
                        state=prior;reverse.append(label);break
                else:raise RuntimeError("SYMBOLIC_PATH_PREIMAGE")
            if state!=(0,)*len(rows):raise RuntimeError("SYMBOLIC_PATH_ROOT")
            witness=(distance,idx,target,tuple(reversed(reverse)))
        else:
            if d.work+walk.projection.reads>=walk.direct:return None
            witness=None
        facts=dict(commuting_path_method="symbolic_product_frontier",
                   symbolic_path_layers=len(walk.layers),
                   symbolic_path_visited=sum(d.counts[u] for u in walk.layers),
                   symbolic_path_peak_frontier=walk.peak,
                   symbolic_path_nodes=len(d.nodes)-2,
                   symbolic_path_accounted_geometry=d.work+walk.projection.reads,
                   symbolic_path_explicit_forward_geometry=walk.direct,
                   symbolic_path_projection_reads=walk.projection.reads)
        return witness,facts
    except (ProofUnavailable,MemoryError,RecursionError):return None
    finally:
        receipt.update(witness_floor=initial,work=0)
        if walk is not None:
            receipt.update(witness_floor=max(initial,sum(walk.d.counts[u] for u in walk.layers),
                                             walk.projection.gross_floor//walk.unit),
                           work=walk.d.work+walk.projection.reads)


def symbolic_nearest(rows,moves,labels,eligible,storage):
    """Exact symbolic shortest path, with reversible exclusion fallback."""
    receipt={}
    result=_symbolic_nearest_forward(rows,moves,labels,eligible,storage,receipt)
    if result is not None:return result
    check=storage.check
    if not eligible or not rows or not moves:return None
    # Only after an actual forward proof refusal. A stabilizer chain
    # cannot prove a directed shortest path; it may prove that every
    # remaining target is unreachable without enumerating the graph.
    from .factor_stabilizers import compile_tuple_orbit
    from time import perf_counter
    unit=len(rows)*len(moves)
    input_lease=max(sum(len(r)*len(moves) for r in rows),
                    sum(len(r)*len(r[0])*len({move[i] for move in moves})
                        for i,r in enumerate(rows)))
    ambient=prod(map(len,rows))
    if input_lease>=ambient*unit:return None
    storage.refresh();started=perf_counter();proof_receipt={}
    proof=compile_tuple_orbit(rows,moves,storage,lease=input_lease,geometry_unit=unit,
                              witness_floor=receipt.get("witness_floor",1),receipt=proof_receipt)
    if proof is None:return None
    sift_upper=len(eligible)*len(rows)*(len(rows)+1)//2
    if receipt.get("work",0)+proof.work+sift_upper>=proof.cardinality*unit+input_lease:return None
    for _,_,target in eligible:
        check()
        if proof.contains(target,check):return None
    return None,dict(commuting_path_method="reversible_tuple_stabilizer_exclusion",
                     tuple_stabilizer_cardinality=proof.cardinality,
                     tuple_stabilizer_conditional_orbits=list(proof.conditional_orbit_sizes),
                     tuple_stabilizer_work=proof.work,
                     tuple_stabilizer_strong_generators=proof_receipt["strong_generators"],
                     tuple_stabilizer_schreier_edges=proof_receipt["schreier_edges"],
                     tuple_stabilizer_faithful_base_size=proof_receipt["faithful_base_size"],
                     tuple_stabilizer_earlier_symbolic_work=receipt.get("work",0),
                     tuple_stabilizer_excluded_targets=len(eligible),
                     tuple_stabilizer_seconds=perf_counter()-started)
