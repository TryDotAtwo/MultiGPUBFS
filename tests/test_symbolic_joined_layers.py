from itertools import product
from math import comb
from random import Random
from time import perf_counter
from multigpubfs import GraphDefinition,open_session
from multigpubfs.symbolic_joined_layers import _Diagram,compile_symbolic_joined_layers
from multigpubfs.structural_storage import ProofStorage
from test_cross_orbit_layers import _oracle,_compare


def _noncommuting_resets(n):
    states=tuple(product(range(2),range(3)));ids={s:i for i,s in enumerate(states)}
    rows=[tuple((i,) for i in range(len(states)))]*n
    moves=tuple(tuple(tuple(ids[(x^(g==f),1+g%2)] for x,_ in states) for f in range(n))
                for g in range(n))
    return rows,moves


def _expected(n):
    # For a nonempty toggle subset of size k, a final reset type
    # present in that subset costs k; an absent type costs k+2.
    a=(n+1)//2;b=n-a
    h=[0]*(n+3);h[0]=1
    for i in range(a+1):
        for j in range(b+1):
            k=i+j;c=comb(a,i)*comb(b,j)
            h[k if i else k+2]+=c
            h[k if j else k+2]+=c
    while not h[-1]:h.pop()
    return tuple(h)


def test_arbitrary_total_map_images_and_set_operations_against_independent_sets():
    rng=Random(712)
    for _ in range(80):
        sizes=tuple(rng.randrange(2,5) for _ in range(rng.randrange(2,5)))
        rows=[tuple((i,) for i in range(n)) for n in sizes]
        moves=tuple(tuple(tuple(rng.randrange(n) for _ in range(n)) for n in sizes)
                    for _ in range(rng.randrange(2,5)))
        d=_Diagram(rows,moves,ProofStorage(None))
        # Operation unit tests deliberately do not impose production
        # economic admission; they test the set algebra itself.
        domain=tuple(product(*(range(n) for n in sizes)))
        d.limit=float("inf")
        sets=[set(rng.sample(domain,rng.randrange(len(domain)+1))) for _ in range(3)]
        roots=[d.from_states(s) for s in sets]
        def decode(u):return set(d.iter_states(u)) if u else set()
        assert decode(d.binary(roots[0],roots[1]))==sets[0]|sets[1]
        assert decode(d.binary(roots[0],roots[1],True))==sets[0]-sets[1]
        assert decode(d.multiunion(roots))==set.union(*sets)
        for g,m in enumerate(moves):
            expect={tuple(t[x] for t,x in zip(m,s)) for s in sets[0]}
            u=d.image(roots[0],d.label_actions[g])
            assert decode(u)==expect and d.counts[u]==len(expect)


def test_noncommuting_all_shared_full_symbolic_layers_and_archive():
    n=16;rows,moves=_noncommuting_resets(n)
    p=compile_symbolic_joined_layers(rows,moves,ProofStorage(None))
    assert p is not None and p.layer_sizes()==_expected(n)
    assert p.cross_orbit["symbolic_projection_reads"]>0
    assert p.cross_orbit["symbolic_retained_nodes"]<p.cross_orbit["symbolic_nodes"]
    ref=_oracle(moves,tuple(map(len,rows)))
    _compare(p,ref)
    print("symbolic projection",p.cross_orbit)


def test_large_public_noncommuting_matrix(tmp_path):
    n=32;rows,moves=_noncommuting_resets(n);w=len(rows[0]);size=w*n
    matrices=[]
    for move in moves:
        M=[0]*(size*size)
        for f,m in enumerate(move):
            for i,j in enumerate(m):M[(f*w+j)*size+f*w+i]=1
        matrices.append((M,2))
    g=GraphDefinition.matrix(size,1,matrices,[1,0,0,0,0,0]*n)
    t=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_matrix"
    f=r.report["coupled_matrix_group_cross_orbit"][0]
    assert f["method"]=="symbolic_product_frontier"
    assert r.layer_sizes==list(_expected(n)) and sum(r.layer_sizes)==2**(n+1)+1
    print("public symbolic",sum(r.layer_sizes),perf_counter()-t,f)


def test_nonabelian_shared_permutations_public_archive(tmp_path):
    from itertools import permutations
    S=tuple(permutations(range(3)));x=(1,0,2);y=(0,2,1)
    def mul(a,b):return tuple(a[j] for j in b)
    local=tuple(product(range(2),S));ids={s:i for i,s in enumerate(local)}
    n=10;w=len(local)
    rows=[tuple((i,) for i in range(w))]*n
    moves=tuple(tuple(tuple(ids[(b^(f==g),mul(x if g%2==0 else y,p))] for b,p in local)
                       for f in range(n)) for g in range(n))
    ref=_oracle(moves,tuple(map(len,rows)))
    p=compile_symbolic_joined_layers(rows,moves,ProofStorage(None))
    assert p is not None and p.domain==3*2**n
    _compare(p,ref)
    graph=GraphDefinition.permutation([[f*w+v for f,m in enumerate(move) for v in m]
                                       for move in moves],list(range(n*w)))
    ref=graph.exact_layers(3*2**n)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(graph,save_all_states=True)
    assert r.report["coupled_permutation_cross_orbit"]["method"]=="symbolic_product_frontier"
    assert r.layer_sizes==list(map(len,ref))
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))
    print("nonabelian symbolic",p.cross_orbit)


def test_arbitrary_full_bfs_diagrams_against_explicit_oracle():
    rng=Random(866)
    for _ in range(50):
        sizes=tuple(rng.randrange(2,5) for _ in range(rng.randrange(2,5)))
        rows=[tuple((i,) for i in range(n)) for n in sizes]
        moves=tuple(tuple(tuple(rng.randrange(n) for _ in range(n)) for n in sizes)
                    for _ in range(rng.randrange(2,5)))
        ref=_oracle(moves,sizes)
        d=_Diagram(rows,moves,ProofStorage(None));d.limit=float("inf")
        front=d.root();seen=front;layers=[front]
        while front:
            nxt=d.binary(d.multiunion(d.image(front,a) for a in d.label_actions),seen,True)
            if not nxt:break
            seen=d.binary(seen,nxt);layers.append(nxt);front=nxt
        assert [d.counts[u] for u in layers]==list(map(len,ref))
        roots=d.compact(layers)
        for u,layer in zip(roots,ref):assert set(d.iter_states(u))==layer


def test_suffix_identity_and_constant_images_on_nonempty_arbitrary_sets():
    rows=[tuple((i,) for i in range(n)) for n in (3,4,2)]
    moves=(
        ((1,2,0),(0,1,2,3),(0,1)),
        ((1,1,1),(3,3,3,3),(1,1)),
        ((0,1,2),(0,1,2,3),(0,1)),
    )
    d=_Diagram(rows,moves,ProofStorage(None));d.limit=float("inf")
    states={(0,1,0),(1,1,1),(2,0,1),(2,3,1)}
    root=d.from_states(states)
    assert d.image(root,d.label_actions[2])==root
    assert set(d.iter_states(d.image(root,d.label_actions[0])))=={((a+1)%3,b,c) for a,b,c in states}
    r=d.image(root,d.label_actions[1])
    assert d.counts[r]==1 and set(d.iter_states(r))=={(1,3,1)}
    other=d.from_states({(0,0,0)})
    assert d.image(other,d.label_actions[1])==r
    assert d.image(0,d.label_actions[1])==0
    assert d.identity_hits>0 and d.constant_hits==2


def test_reclaim_keeps_committed_roots_and_clears_transient_references():
    from itertools import product
    rows=[tuple((i,) for i in range(n)) for n in (3,4,2)]
    moves=(((1,2,0),(0,2,1,3),(1,0)),((2,2,2),(1,1,1,1),(0,0)))
    d=_Diagram(rows,moves,ProofStorage(None));d.limit=float("inf")
    a={(0,1,0),(0,2,1),(2,3,1)};b={(1,0,0),(1,1,0)}
    u=d.from_states(a);v=d.from_states(b);union=d.binary(u,v)
    dead=d.from_states(set(product(range(3),range(4),range(2))))
    d.image(dead,d.label_actions[1])
    before=d.live_nodes()
    assert d.reclaim((u,v,union))
    assert d.live_nodes()<before
    assert set(d.iter_states(u))==a and set(d.iter_states(v))==b
    assert set(d.iter_states(union))==a|b
    for i,m in enumerate(moves):
        assert set(d.iter_states(d.image(union,d.label_actions[i])))=={
            tuple(t[x] for t,x in zip(m,s)) for s in a|b}
    assert d.gc_reclaimed_nodes>0


def test_storage_refusal_retries_exact_committed_bfs_layer():
    from multigpubfs.symbolic_joined_layers import _SymbolicWalk,_edge_bytes
    from multigpubfs.structural_storage import ProofStorageExceeded
    rows,moves=_noncommuting_resets(16)
    storage=ProofStorage(None);walk=_SymbolicWalk(rows,moves,storage)
    while len(walk.layers)<7:assert walk.step()
    saved=tuple(walk.layers);saved_direct=walk.direct
    frontier_count=walk.d.counts[walk.front]
    retain=storage.retain;calls=[0]
    def fail_once(size):
        calls[0]+=1
        if calls[0]==10:raise ProofStorageExceeded
        return retain(size)
    storage.retain=fail_once
    assert walk.step()
    storage.retain=retain
    assert tuple(walk.layers[:-1])==saved
    assert walk.direct==saved_direct+frontier_count*walk.unit
    assert walk.d.gc_runs==1
    while walk.step():pass
    assert tuple(walk.d.counts[u] for u in walk.layers)==_expected(16)


def test_cartesian_cylinder_image_maps_suffix_once():
    rows=[tuple((i,) for i in range(n)) for n in (8,3,2)]
    moves=(((1,2,1,4,1,4,2,7),(1,2,0),(1,0)),)
    d=_Diagram(rows,moves,ProofStorage(None));d.limit=float("inf")
    states={(a,b,c) for a in range(8) for b,c in ((0,0),(2,1))}
    root=d.from_states(states)
    before=d.apply_calls
    image=d.image(root,d.label_actions[0])
    expect={tuple(m[v] for m,v in zip(moves[0],s)) for s in states}
    assert set(d.iter_states(image))==expect
    assert d.counts[image]==len(expect)
    assert d.cylinder_hits>0 and d.apply_calls-before<8


def test_live_object_budget_reclaims_dead_nodes_before_fallback():
    """A simulated workspace ceiling, not a physical RSS experiment."""
    from sys import getsizeof as sz
    from multigpubfs.symbolic_joined_layers import _SymbolicWalk,_edge_bytes
    from multigpubfs.structural_storage import ProofStorageExceeded
    def footprint(d):
        n=sum(sz(x) for x in (d.nodes,d.counts,d.intern,d.uniform))
        n+=sum(sz(x)+_edge_bytes(x[1])+sz(d.counts[i])
               for i,x in enumerate(d.nodes) if x is not None)
        for name in ("unions","multiunions","diffs","images","constant_images",
                     "full_local_images","action_index"):
            cat=getattr(d,name)
            n+=sz(cat)+sum(sz(k)+sz(v) for k,v in cat.items())
        return n
    class Budget(ProofStorage):
        def __init__(self,cap):
            self.cap=cap;self.walk=None;super().__init__(None)
        def refresh(self):
            self.remaining=self.cap-(footprint(self.walk.d) if self.walk is not None else 0)
    n=32
    rows=[tuple((i,) for i in range(3))]+[((0,),(1,))]*n
    moves=tuple(((1+g%2,)*3,)+tuple((1,0) if f==g else (0,1)
                                      for f in range(n)) for g in range(n))
    reference=_SymbolicWalk(rows,moves,ProofStorage(None));observed=[]
    while reference.step():observed.append(footprint(reference.d))
    cap=observed[len(observed)//2]
    del reference
    results=[]
    for recover in (False,True):
        storage=Budget(cap);walk=_SymbolicWalk(rows,moves,storage)
        storage.walk=walk;storage.refresh()
        if not recover:walk.d.reclaim=lambda roots:False
        try:
            while walk.step():pass
        except ProofStorageExceeded:
            assert not recover
            results.append(False)
        else:
            assert recover
            assert tuple(walk.d.counts[u] for u in walk.layers)==_expected(n)
            assert walk.d.gc_reclaimed_nodes>0
            results.append(True)
        print("synthetic budget",cap,"recovery",recover,"layers",len(walk.layers),
              "gc",walk.d.gc_runs,"reclaimed",walk.d.gc_reclaimed_nodes,
              "retained",footprint(walk.d))
    assert results==[False,True]


def test_full_cylinder_compact_algebra():
    from multigpubfs.symbolic_joined_layers import _FullCylinder,_edge_bytes
    rows=[tuple((i,) for i in range(n)) for n in (120,4,3)]
    moves=(((tuple((i+7)%120 for i in range(120))), (1,1,2,0),(2,1,0)),)
    d=_Diagram(rows,moves,ProofStorage(None));d.limit=float("inf")
    a={(i,j,k) for i in range(120) for j,k in ((0,0),(1,1))}
    b={(i,j,k) for i in range(120) for j,k in ((1,1),(3,2))}
    u=d.from_states(a);v=d.from_states(b)
    assert isinstance(d.nodes[u][1],_FullCylinder)
    assert _edge_bytes(d.nodes[u][1])<_edge_bytes(tuple(d.nodes[u][1]))
    assert set(d.iter_states(d.binary(u,v)))==a|b
    assert set(d.iter_states(d.binary(u,v,True)))==a-b
    assert set(d.iter_states(d.multiunion((u,v))))==a|b
    img=d.image(u,d.label_actions[0])
    assert set(d.iter_states(img))=={tuple(m[x] for m,x in zip(moves[0],s)) for s in a}
    assert d.contains(img,next(iter(d.iter_states(img))))
    roots=d.compact((u,v,img))
    assert set(d.iter_states(roots[0]))==a
    assert isinstance(d.nodes[roots[0]][1],_FullCylinder)


def test_large_implicit_full_cylinder_product():
    from multigpubfs.symbolic_joined_layers import _FullCylinder
    n=1000;rows=[range(n)]*4
    moves=(tuple(tuple((i+7)%n for i in range(n)) for _ in rows),)
    d=_Diagram(rows,moves,ProofStorage(None));d.limit=float("inf")
    a=b=1
    for level in range(3,-1,-1):
        a=d.node(level,((v,a) for v in range(n) if level!=3 or v<n//2))
        b=d.node(level,((v,b) for v in range(n) if level!=3 or v>=n//4))
    u=d.binary(a,b);v=d.binary(a,b,True);image=d.image(u,d.label_actions[0])
    assert d.counts[u]==d.counts[image]==n**4
    assert d.counts[v]==n**4//4
    assert isinstance(d.nodes[u][1],_FullCylinder)
    assert d.contains(v,(n-1,n-1,n-1,n//4-1))
    assert not d.contains(v,(n-1,n-1,n-1,n//4))


def test_partial_interval_diagram_arbitrary_run_union_diff_image_and_compaction():
    from multigpubfs.symbolic_joined_layers import _RunEdges
    rng=Random(151)
    for _ in range(50):
        n=rng.randrange(12,50);rows=[range(n),range(4)]
        moves=((tuple(rng.randrange(n) for _ in range(n)),(1,1,3,2)),)
        d=_Diagram(rows,moves,ProofStorage(None));d.limit=float("inf")
        sets=[]
        for _ in range(4):
            endpoints=sorted(rng.sample(range(n),4))
            sets.append({(v,c) for a,b,c in ((endpoints[0],endpoints[1],1),(endpoints[2],endpoints[3],2))
                         for v in range(a,b)})
        roots=[d.from_states(s) for s in sets]
        for i in range(1,4):
            u=d.binary(roots[0],roots[i]);v=d.binary(roots[0],roots[i],True)
            assert set(d.iter_states(u))==sets[0]|sets[i]
            assert (set(d.iter_states(v)) if v else set())==sets[0]-sets[i]
        total=d.multiunion(roots)
        assert total==d.from_states(set.union(*sets))
        assert set(d.iter_states(total))==set.union(*sets)
        im=d.image(total,d.label_actions[0])
        expected={tuple(m[v] for m,v in zip(moves[0],s)) for s in set.union(*sets)}
        assert set(d.iter_states(im))==expected
        for s in product(range(n),range(4)):assert d.contains(im,s)==(s in expected)
        mapped=d.compact([total,im])
        assert set(d.iter_states(mapped[0]))==set.union(*sets)
        assert set(d.iter_states(mapped[1]))==expected


def test_large_interval_valued_multisuffix_nodes():
    from multigpubfs.symbolic_joined_layers import _RunEdges
    n=10000;rows=[range(n)]*4
    moves=(tuple(tuple((i+7)%n for i in range(n)) for _ in rows),)
    d=_Diagram(rows,moves,ProofStorage(None));d.limit=float("inf")
    def rectangle(lo,hi):
        child=1
        for level in range(3,-1,-1):child=d.node(level,((v,child) for v in range(lo,hi)))
        return child
    a=rectangle(0,n//2);b=rectangle(n//4,3*n//4);c=rectangle(n//2,n)
    assert isinstance(d.nodes[a][1],_RunEdges)
    d.work=0
    u=d.binary(a,b);v=d.binary(a,b,True);w=d.multiunion((a,b,c))
    assert d.counts[u]==2*(n//2)**4-(n//4)**4
    assert d.counts[v]==(n//2)**4-(n//4)**4
    assert d.counts[w]==3*(n//2)**4-2*(n//4)**4
    assert d.work<n # actual run work, not expanded local edges
    assert d.contains(w,(n-1,)*4) and not d.contains(w,(0,n-1,0,0))
    mapped=d.compact((u,v,w))
    assert d.counts[mapped[-1]]==3*(n//2)**4-2*(n//4)**4
