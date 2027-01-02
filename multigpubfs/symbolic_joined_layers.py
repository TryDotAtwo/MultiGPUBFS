"""Exact finite product-map BFS with shared multi-valued decision diagrams.

A node denotes a set of suffix tuples at one fixed coordinate level.
Noninjective images union all colliding suffixes; visited subtraction
is exact. No commutation or inverse assumption.
"""
from collections import defaultdict
from sys import getsizeof
from math import prod
from .structural_storage import ProofUnavailable,ProofStorageExceeded,ProofProgress


class _FullCylinder:
    """All local values share one exact suffix; no per-value edge storage."""
    __slots__=("width","child")
    def __init__(self,width,child):self.width=width;self.child=child
    def __len__(self):return self.width
    def __iter__(self):
        for v in range(self.width):yield v,self.child
    def __getitem__(self,i):
        if not 0<=i<self.width:raise IndexError(i)
        return i,self.child
    def __hash__(self):return hash((self.width,self.child))
    def __eq__(self,other):
        return isinstance(other,_FullCylinder) and self.width==other.width and self.child==other.child


class _RunEdges:
    """Canonical adjacent value intervals with one exact suffix per run."""
    __slots__=("runs","size")
    def __init__(self,runs):
        self.runs=tuple(runs);self.size=sum(b-a for a,b,_ in self.runs)
    def __len__(self):return self.size
    def __iter__(self):
        for a,b,c in self.runs:
            for v in range(a,b):yield v,c
    def __hash__(self):return hash(self.runs)
    def __eq__(self,other):return isinstance(other,_RunEdges) and self.runs==other.runs
    def at(self,v):
        from bisect import bisect_right
        i=bisect_right(self.runs,v,key=lambda r:r[0])-1
        if i>=0 and v<self.runs[i][1]:return self.runs[i][2]
        return 0


def _edge_bytes(edges):
    if isinstance(edges,_FullCylinder):return getsizeof(edges)
    if isinstance(edges,_RunEdges):
        return getsizeof(edges)+getsizeof(edges.size)+getsizeof(edges.runs)+sum(
            getsizeof(r)+getsizeof(r[0])+getsizeof(r[1]) for r in edges.runs)
    return getsizeof(edges)+sum(map(getsizeof,edges))


def _child_ids(edges):
    if isinstance(edges,_FullCylinder):yield edges.child
    elif isinstance(edges,_RunEdges):
        for _,_,c in edges.runs:yield c
    else:
        for _,c in edges:yield c


def _runs(edges):
    if isinstance(edges,_FullCylinder):yield 0,edges.width,edges.child
    elif isinstance(edges,_RunEdges):yield from edges.runs
    else:
        for v,c in edges:yield v,v+1,c


def _append_run(out,a,b,c):
    if not c or a==b:return
    if out and out[-1][1]==a and out[-1][2]==c:
        x,_,_=out[-1];out[-1]=(x,b,c)
    else:out.append((a,b,c))


def _edge_work(edges):
    if isinstance(edges,_FullCylinder):return 1
    if isinstance(edges,_RunEdges):return len(edges.runs)
    return len(edges)


class _Diagram:
    def __init__(self,rows,moves,storage):
        self.rows=rows;self.moves=moves;self.storage=storage
        self.width=len(rows);self.check=storage.check
        self.nodes=[None,None];self.counts=[0,1];self.uniform=[0,0];self.intern={}
        self.unions={};self.multiunions={};self.diffs={};self.images={}
        self.work=0;self.limit=2*sum(len(m) for a in moves for m in a)
        # Suffix action interning shares exact equal future map programs.
        self.actions=[None];self.action_index={};self.label_actions=[]
        self.image_cache_hits=0;self.apply_calls=0;self.extend=None
        self.identity_suffix=[True];self.constant_suffix=[True]
        self.constant_images={};self.full_local_images={};self.identity_hits=0;self.constant_hits=0
        self.cylinder_hits=0
        self.gc_runs=0;self.gc_reclaimed_nodes=0;self.gc_reclaimed_cache_entries=0
        self.allocated_nodes=0;self.current_nodes=0
        for move in moves:
            suffix=0
            for local in reversed(move):
                self.check();self.add(len(local))
                key=local,suffix
                j=self.action_index.get(key)
                if j is None:
                    j=len(self.actions)
                    storage.retain(getsizeof(key)+getsizeof(j)+6*storage.pointer)
                    self.action_index[key]=j;self.actions.append(key)
                    identity=self.identity_suffix[suffix];constant=self.constant_suffix[suffix]
                    if identity or constant:
                        # Only inspect a local map if a suffix property can
                        # survive. Charge this additional concrete map scan.
                        self.add(len(local));first=local[0]
                        for i,v in enumerate(local):
                            self.check()
                            identity=identity and i==v
                            constant=constant and v==first
                            if not identity and not constant:break
                    self.identity_suffix.append(identity)
                    self.constant_suffix.append(constant)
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
        if isinstance(edges,_FullCylinder):
            if not edges.child:return 0
            if edges.width!=len(self.rows[level]):raise RuntimeError("SYMBOLIC_CYLINDER_WIDTH")
            self.add()
            common=edges.child;count=edges.width*self.counts[common]
        else:
            if isinstance(edges,_RunEdges):
                runs=edges.runs
                self.add(len(runs))
            else:
                edges=tuple((v,c) for v,c in edges if c)
                if not edges:return 0
                self.add(len(edges))
                # A single run is the minimum possible extra representation.
                # Only inspect runs if that minimum could beat the sparse tuple.
                if self.storage.tuple_bytes(len(edges))+len(edges)*getsizeof((0,1))<=_edge_bytes(_RunEdges(((0,1,1),))):
                    common=edges[0][1]
                    if any(c!=common for _,c in edges):common=0
                    count=sum(self.counts[c] for _,c in edges)
                    runs=None
                else:
                    tmp=[]
                    for v,c in edges:_append_run(tmp,v,v+1,c)
                    runs=tuple(tmp)
                    self.add(len(runs))
            if runs is not None:
                if not runs:return 0
                common=runs[0][2];count=0
                for a,b,c in runs:
                    if c!=common:common=0
                    count+=(b-a)*self.counts[c]
                if len(runs)==1 and runs[0][:2]==(0,len(self.rows[level])):
                    edges=_FullCylinder(len(self.rows[level]),common)
                else:
                    candidate=_RunEdges(runs)
                    sparse=self.storage.tuple_bytes(candidate.size)+candidate.size*getsizeof((0,1))
                    if _edge_bytes(candidate)<sparse:
                        edges=candidate
                    elif isinstance(edges,_RunEdges):
                        self.storage.fits(sparse)
                        self.add(candidate.size);edges=tuple(candidate)
            elif common and len(edges)==len(self.rows[level]) and all(i==v for i,(v,_) in enumerate(edges)):
                candidate=_FullCylinder(len(edges),common)
                if _edge_bytes(candidate)<_edge_bytes(edges):edges=candidate
        key=level,edges
        j=self.intern.get(key)
        if j is not None:return j
        j=len(self.nodes)
        self.storage.retain(getsizeof(key)+_edge_bytes(edges)+
                            getsizeof(count)+getsizeof(j)+6*self.storage.pointer)
        self.nodes.append(key);self.counts.append(count);self.uniform.append(common);self.intern[key]=j
        self.allocated_nodes+=1;self.current_nodes+=1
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
        if isinstance(A,_FullCylinder) and isinstance(B,_FullCylinder):
            c=self.binary(A.child,B.child,difference)
            result=self.node(level,_FullCylinder(A.width,c))
            self.storage.retain(getsizeof(key)+3*self.storage.pointer)
            memo[key]=result
            return result
        if isinstance(A,_RunEdges) or isinstance(B,_RunEdges) or isinstance(A,_FullCylinder) or isinstance(B,_FullCylinder):
            # Endpoint sweep, exact on the constant-child intervals.
            ai=iter(_runs(A));bi=iter(_runs(B));a=next(ai,None);b=next(bi,None);out=[]
            while a is not None or b is not None:
                self.check();self.add()
                if b is None or a is not None and a[1]<=b[0]:
                    _append_run(out,*a);a=next(ai,None);continue
                if a is None or b[1]<=a[0]:
                    if not difference:_append_run(out,*b)
                    b=next(bi,None);continue
                lo=max(a[0],b[0]);hi=min(a[1],b[1])
                if a[0]<lo:_append_run(out,a[0],lo,a[2])
                if b[0]<lo and not difference:_append_run(out,b[0],lo,b[2])
                _append_run(out,lo,hi,self.binary(a[2],b[2],difference))
                a=next(ai,None) if a[1]==hi else (hi,a[1],a[2])
                b=next(bi,None) if b[1]==hi else (hi,b[1],b[2])
            result=self.node(level,_RunEdges(out))
        else:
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
        level=self.nodes[key[0]][0]
        if all(isinstance(self.nodes[u][1],_FullCylinder) for u in key):
            if any(self.nodes[u][0]!=level for u in key):raise RuntimeError("SYMBOLIC_NODE_LEVEL")
            child=self.multiunion(self.nodes[u][1].child for u in key)
            result=self.node(level,_FullCylinder(len(self.rows[level]),child))
            self.storage.retain(getsizeof(key)+3*self.storage.pointer)
            self.multiunions[key]=result
            return result
        operands=tuple(self.nodes[u] for u in key)
        if any(lev!=level for lev,_ in operands):raise RuntimeError("SYMBOLIC_NODE_LEVEL")
        run_count=sum(_edge_work(edges) for _,edges in operands)
        expanded=sum(len(edges) for _,edges in operands)
        if 2*run_count*(1+(2*run_count).bit_length())<expanded:
            # A value interval has the same active suffix set between
            # consecutive endpoints. Keep multiplicity to remove only
            # the departing occurrence of a shared child.
            self.storage.fits(2*run_count*(self.storage.tuple_bytes(3)+3*getsizeof(0)+self.storage.pointer))
            events=[]
            for _,edges in operands:
                for a,b,c in _runs(edges):
                    self.check();self.add(2)
                    events.append((a,c,1));events.append((b,c,-1))
            self.add(len(events)*len(events).bit_length())
            events.sort()
            active={};out=[];before=events[0][0];i=0
            while i<len(events):
                self.check();v=events[i][0]
                if v>before and active:
                    self.add(len(active))
                    _append_run(out,before,v,self.multiunion(active))
                while i<len(events) and events[i][0]==v:
                    _,c,delta=events[i];i+=1;self.add()
                    n=active.get(c,0)+delta
                    if n:active[c]=n
                    else:active.pop(c,None)
                before=v
            if active:raise RuntimeError("SYMBOLIC_INTERVAL_EVENTS")
            result=self.node(level,_RunEdges(out))
            self.storage.retain(getsizeof(key)+3*self.storage.pointer)
            self.multiunions[key]=result
            return result
        by_value=defaultdict(set)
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

    def _constant_image(self,level,action):
        if not action:return 1
        saved=self.constant_images.get(action)
        if saved is not None:return saved
        self.check();self.add()
        local,suffix=self.actions[action]
        child=self._constant_image(level+1,suffix)
        result=self.node(level,((local[0],child),))
        self.storage.retain(3*self.storage.pointer)
        self.constant_images[action]=result
        return result

    def image(self,node,action):
        if node<2:return node
        if self.identity_suffix[action]:
            self.check();self.add();self.identity_hits+=1
            return node
        if self.constant_suffix[action]:
            self.check();self.add();self.constant_hits+=1
            return self._constant_image(self.nodes[node][0],action)
        key=node,action
        old=self.images.get(key)
        if old is not None:self.image_cache_hits+=1;return old
        self.check();self.add();self.apply_calls+=1
        level,edges=self.nodes[node];local,suffix=self.actions[action]
        common=self.uniform[node]
        if common:
            # A cylinder A x S maps to local(A) x suffix(S). Apply
            # the suffix exactly once, including noninjective images.
            self.cylinder_hits+=1
            z=self.image(common,suffix)
            support=None
            if len(edges)==len(local):
                support=self.full_local_images.get(local)
                if support is None:
                    self.add(len(local))
                    self.storage.fits(self.storage.tuple_bytes(len(local))+len(local)*4*self.storage.pointer)
                    support=tuple(sorted(set(local)))
                    self.storage.retain(getsizeof(support)+4*self.storage.pointer)
                    self.full_local_images[local]=support
                if len(support)==len(local):
                    result=node if z==common else self.node(level,_FullCylinder(len(local),z))
                else:result=self.node(level,((v,z) for v in support))
            else:
                self.add(len(edges))
                self.storage.fits(self.storage.tuple_bytes(len(edges))+len(edges)*4*self.storage.pointer)
                support=tuple(sorted({local[v] for v,_ in edges}))
                result=self.node(level,((v,z) for v in support))
            self.storage.retain(getsizeof(key)+3*self.storage.pointer)
            self.images[key]=result
            return result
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
            edges=self.nodes[node][1]
            if isinstance(edges,_FullCylinder):
                self.add()
                if not 0<=v<edges.width:return False
                node=edges.child
                continue
            if isinstance(edges,_RunEdges):
                self.add(max(1,len(edges.runs).bit_length()))
                node=edges.at(v);continue
            for x,c in edges:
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

    def live_nodes(self):
        return self.current_nodes

    def reclaim(self,roots):
        """Release only acquisition caches and nodes outside committed roots.

        IDs are stable; parent IDs are strictly larger than every child.
        Mark downward in one scan, then remove unmarked payloads. Do not
        copy the live DAG while the host is under memory pressure.
        """
        check=self.check
        caches=(self.unions,self.multiunions,self.diffs,self.images,self.constant_images,self.full_local_images)
        entries=sum(map(len,caches))
        self.add(entries)
        for cache in caches:cache.clear()
        self.storage.refresh()
        self.storage.retain(getsizeof(bytearray())+len(self.nodes))
        keep=bytearray(len(self.nodes))
        keep[0]=keep[1]=1
        for u in roots:
            check();keep[u]=1
        for u in range(len(self.nodes)-1,1,-1):
            check();self.add()
            row=self.nodes[u]
            if row is None:
                if keep[u]:raise RuntimeError("SYMBOLIC_DANGLING_ROOT")
                continue
            if keep[u]:
                for v in _child_ids(row[1]):
                    self.add();keep[v]=1
        reclaimed=0
        for u in range(len(self.nodes)-1,1,-1):
            check();self.add()
            row=self.nodes[u]
            if row is not None and not keep[u]:
                del self.intern[row]
                self.nodes[u]=None;self.counts[u]=0;self.uniform[u]=0;reclaimed+=1
        # Uncommitted tail IDs can be discarded outright. Interior holes
        # remain reserved so no surviving reference can change meaning.
        while len(self.nodes)>2 and self.nodes[-1] is None:
            self.nodes.pop();self.counts.pop();self.uniform.pop()
        del keep
        self.current_nodes-=reclaimed
        self.gc_runs+=1;self.gc_reclaimed_nodes+=reclaimed
        self.gc_reclaimed_cache_entries+=entries
        self.storage.refresh()
        return bool(reclaimed or entries)

    def compact(self,layers):
        check=self.check
        reachable=set(layers);todo=list(layers)
        self.storage.fits(len(self.nodes)*(4*self.storage.pointer+getsizeof(1)))
        for u in todo:
            check();level,edges=self.nodes[u]
            self.add(1)
            for v in _child_ids(edges):
                self.add()
                if v>1 and v not in reachable:
                    reachable.add(v);todo.append(v)
        # Bottom-up IDs ensure every mapped child already exists.
        remap={0:0,1:1};nodes=[None,None];counts=[0,1];uniform=[0,0]
        for u in sorted(reachable):
            check();level,edges=self.nodes[u]
            self.add(1+_edge_work(edges))
            mapped=(_FullCylinder(edges.width,remap[edges.child]) if isinstance(edges,_FullCylinder)
                    else _RunEdges((a,b,remap[c]) for a,b,c in edges.runs) if isinstance(edges,_RunEdges)
                    else tuple((v,remap[c]) for v,c in edges))
            key=level,mapped
            self.storage.retain(getsizeof(key)+_edge_bytes(key[1])
                                +getsizeof(self.counts[u])+5*self.storage.pointer)
            remap[u]=len(nodes);nodes.append(key);counts.append(self.counts[u]);uniform.append(remap[self.uniform[u]])
        roots=tuple(remap[u] for u in layers)
        self.nodes=nodes;self.counts=counts;self.uniform=uniform;self.current_nodes=len(nodes)-2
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
        self.profile_count=diagram.live_nodes()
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
        setup=d.work+g*f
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

    def _attempt_step(self):
        d=self.d;check=self.check;front=self.front
        images=[];g=len(d.label_actions)
        for i,action in enumerate(d.label_actions):
            check();images.append(d.image(front,action));self.progress.advance(1,g-i-1)
        following=d.binary(d.multiunion(images),self.visited,True)
        if not following:
            self.front=0
            return False
        # Commit both roots only after the union succeeds. A failed
        # attempt retains the previous exact frontier and visited set.
        visited=d.binary(self.visited,following)
        self.front=following;self.visited=visited
        self.layers.append(following)
        self.peak=max(self.peak,d.counts[following]);self.storage.refresh()
        return True

    def step(self):
        d=self.d;check=self.check;front=self.front
        if not front:return False
        check()
        self.direct+=d.counts[front]*self.unit
        d.limit=self.setup+max(max(self.floor,self.direct)-self.projection.reads,self.projection.floor)
        try:return self._attempt_step()
        except ProofStorageExceeded:
            # Once the exception frame is released, reclaim committed
            # layer/visited roots. No repeated retry without new progress.
            pass
        if not d.reclaim((*self.layers,self.visited)):raise ProofStorageExceeded
        return self._attempt_step()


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
                   symbolic_nodes=d.allocated_nodes,symbolic_action_suffixes=len(d.actions)-1,
                   symbolic_identity_suffix_hits=d.identity_hits,symbolic_constant_suffix_hits=d.constant_hits,symbolic_cylinder_image_hits=d.cylinder_hits,
                   symbolic_gc_runs=d.gc_runs,symbolic_gc_reclaimed_nodes=d.gc_reclaimed_nodes,
                   symbolic_gc_reclaimed_cache_entries=d.gc_reclaimed_cache_entries,
                   symbolic_full_cylinders=sum(isinstance(row[1],_FullCylinder) for row in d.nodes if row is not None),
                   symbolic_run_nodes=sum(isinstance(row[1],_RunEdges) for row in d.nodes if row is not None),
                   symbolic_image_calls=d.apply_calls,symbolic_image_cache_hits=d.image_cache_hits,
                   symbolic_union_entries=len(d.unions),symbolic_multiunion_entries=len(d.multiunions),
                   symbolic_difference_entries=len(d.diffs),symbolic_image_entries=len(d.images),
                   symbolic_projection_reads=projection.reads,symbolic_projection_witnesses=projection.max_witnesses,
                   symbolic_projection_subsets=projection.subsets,
                   explicit_map_read_geometry=direct,peak_frontier=peak)
        # Retain no acquisition caches in the immutable result.
        d.intern.clear();d.unions.clear();d.multiunions.clear();d.diffs.clear();d.images.clear();d.constant_images.clear();d.full_local_images.clear()
        d.actions.clear();d.action_index.clear();d.label_actions.clear()
        d.identity_suffix.clear();d.constant_suffix.clear()
        storage.refresh()
        # Every allocated node and edge is an upper bound for work of
        # the two compacting passes. Do not buy optional compaction
        # where even this conservative price would consume the gain.
        if d.work+projection.reads+len(d.nodes)-2<direct:
            d.limit=direct-projection.reads-1
            d.add(len(d.nodes)-2)
            compact_cap=2*sum(1+_edge_work(row[1])
                              for row in d.nodes if row is not None)
            if d.work+projection.reads+compact_cap<direct:
                try:layers=d.compact(layers)
                except (ProofUnavailable,MemoryError):pass
        d.moves=()
        if d.work+projection.reads>=direct:return None
        facts.update(symbolic_retained_nodes=d.live_nodes(),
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
