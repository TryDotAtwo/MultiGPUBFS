from collections import Counter
from random import Random
from multigpubfs import GraphDefinition,open_session
from multigpubfs.commuting_profiles import compile_commuting_profiles
from multigpubfs.commuting_layers import certified_independence
from multigpubfs.structural_storage import ProofStorage
from multigpubfs.matrix_coupled_layers import compile_coupled_matrix_layers


def _oracle(moves,root):
    seen={root};layers=[{root}]
    while True:
        nxt={tuple(m[x] for m,x in zip(g,row)) for row in layers[-1] for g in moves}-seen
        if not nxt:return layers
        seen|=nxt;layers.append(nxt)


def _compare(plan,ref):
    assert plan.layer_sizes()==tuple(map(len,ref))
    for d,layer in enumerate(ref):
        rows=list(plan.iter_layer_states(d))
        assert len(rows)==len(set(rows))==len(layer)
        assert set(rows)==set(map(tuple,layer))


def _edge_resets(n, scrambled=False):
    I=[int(i==j) for i in range(n) for j in range(n)]
    moves=[]
    for g in range(n):
        a=I.copy();a[g*n+g]=0;h=(g+1)%n;a[h*n+h]=0
        moves.append((a,0))
    if scrambled:
        order=list(range(n));Random(77).shuffle(order)
        moves=[([m[i*n+j] for i in order for j in order],q) for m,q in moves]
    return GraphDefinition.matrix(n,1,moves,[1]*n)


def _cycle_histogram(n):
    # Finite automaton for cyclic reset runs. 0 = previous free;
    # 1 = incomplete length-one run; 2 = positive even run;
    # 3 = odd run of length at least 3. Starting a run and extending
    # even->odd costs one edge. A free vertex cannot end a length-one
    # run. The all-reset cycle is corrected for its parity ambiguity.
    edges=(((0,0),(1,1)),((2,0),),((0,0),(3,1)),((0,0),(2,0)))
    result=Counter()
    for start in range(4):
        paths=Counter({(start,0):1})
        for _ in range(n):
            nxt=Counter()
            for (s,d),w in paths.items():
                for t,c in edges[s]:nxt[t,d+c]+=w
            paths=nxt
        for (s,d),w in paths.items():
            if s==start:result[d]+=w
    if n%2==0:result[n//2]-=1
    else:result[(n+1)//2]+=1
    return [result[d] for d in range(max(result)+1)]


def test_edge_resets_match_exact_scrambled_archive(tmp_path):
    for n in (5,8):
        g=_edge_resets(n,True)
        p=compile_coupled_matrix_layers(g)
        assert p is not None and p.group_separator_peak_factors==(2,)
        ref=g.exact_layers(2**n)
        _compare(p,ref)
        assert p.layer_sizes()==tuple(_cycle_histogram(n))
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.report["coupled_matrix_group_separator_peak_factors"]==[2]
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))


def test_large_cycle_no_exclusive_factors(tmp_path):
    n=80
    g=_edge_resets(n)
    expected=_cycle_histogram(n)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.layer_sizes==expected
    assert r.report["coupled_matrix_group_separator_peak_domain"]==[4]
    assert r.report["coupled_matrix_group_enumerated_states"]==[0]


def test_arbitrary_commuting_factor_maps_on_overlapping_supports():
    rng=Random(536)
    for _ in range(180):
        n=rng.randint(3,6)
        sizes=[rng.randint(2,4) for _ in range(n)]
        I=[tuple(range(d)) for d in sizes]
        a=[]
        for f,d in enumerate(sizes):
            m=I[f]
            while m==I[f]:m=tuple(rng.randrange(d) for _ in range(d))
            a.append(m)
        moves=[]
        for g in range(n):
            m=I.copy();m[g]=a[g];m[(g+1)%n]=a[(g+1)%n]
            moves.append(tuple(m))
        rows=[[(x,) for x in range(d)] for d in sizes]
        p=compile_commuting_profiles(rows,moves,None)
        assert p is not None and hasattr(p,"separator_peak_domain")
        _compare(p,_oracle(moves,(0,)*n))


def test_noncentral_components_without_exclusive_factors():
    # Each local factor contains two hidden 3-state variables, belonging
    # to the adjacent groups. Operators inside one group need not
    # commute; different groups act on independent coordinates of
    # the *same* factor. No factor is exclusive to any group.
    for n in (3,4):
        I=tuple(range(9))
        moves=[]
        for i in range(n):
            for f in ((1,0,2),(0,2,1)):
                a=[I]*n
                a[i]=tuple(f[x//3]*3+x%3 for x in range(9))
                a[(i+1)%n]=tuple(x//3*3+f[x%3] for x in range(9))
                moves.append(tuple(a))
        rows=[[(x,) for x in range(9)]]*n
        cert=certified_independence(moves,ProofStorage(None))
        p=compile_commuting_profiles(rows,moves,None,cert)
        assert p is not None and p.component_count==n
        assert p.separator_peak_factors==2
        _compare(p,_oracle(moves,(0,)*n))


def test_arbitrary_overlapping_factor_hypergraphs():
    rng=Random(362)
    for _ in range(140):
        labels=rng.randint(3,6)
        factors=rng.randint(labels,labels+2)
        sizes=[rng.randint(2,3) for _ in range(factors)]
        identity=[tuple(range(d)) for d in sizes]
        moves=[identity.copy() for _ in range(labels)]
        for f,d in enumerate(sizes):
            active=rng.sample(range(labels),rng.randint(2,labels-1))
            m=identity[f]
            while m==identity[f]:m=tuple(rng.randrange(d) for _ in range(d))
            for g in active:moves[g][f]=m
        moves=tuple(dict.fromkeys(tuple(g) for g in moves))
        rows=[[(x,) for x in range(d)] for d in sizes]
        p=compile_commuting_profiles(rows,moves,None)
        if p is not None:_compare(p,_oracle(moves,(0,)*factors))


def _exclusive_edge_resets(n):
    # Each generator changes two shared factors and its own exclusive
    # factor. The old fixed interface would keep all n shared bits.
    k=2*n
    I=[int(i==j) for i in range(k) for j in range(k)]
    moves=[]
    for g in range(n):
        a=I.copy()
        for f in (g,(g+1)%n,n+g):a[f*k+f]=0
        moves.append((a,0))
    return GraphDefinition.matrix(k,1,moves,[1]*k)


def test_selector_moves_interface_even_when_exclusive_route_exists(tmp_path):
    from math import comb
    n=36
    g=_exclusive_edge_resets(n)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.layer_sizes==[comb(n,d) for d in range(n+1)]
    assert r.report["coupled_matrix_group_separator_peak_domain"]==[4]


def test_permutation_overlapping_mixed_periods_archive(tmp_path):
    from math import prod
    from multigpubfs.coupled_layers import compile_coupled_layers
    periods=[3,4,5,3,4,5]
    n=len(periods);starts=[sum(periods[:i]) for i in range(n)]
    width=sum(periods);start=[v for q in periods for v in [1]+[0]*(q-1)]
    moves=[]
    for g in range(n):
        p=list(range(width))
        for f in (g,(g+1)%n):
            b=starts[f];q=periods[f]
            p[b:b+q]=list(range(b+1,b+q))+[b]
        moves.append(p)
    order=list(range(width));Random(28).shuffle(order)
    inv={x:i for i,x in enumerate(order)}
    g=GraphDefinition.permutation([[inv[p[x]] for x in order] for p in moves],
                                  [start[x] for x in order])
    p=compile_coupled_layers(g,None)
    assert p.separator_peak_factors==2
    ref=g.exact_layers(prod(periods))
    _compare(p,ref)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_permutation"
    assert r.report["coupled_permutation_separator_peak_factors"]==2
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))
