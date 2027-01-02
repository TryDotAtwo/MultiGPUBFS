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
