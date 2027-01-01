from collections import Counter,defaultdict
from random import Random
from multigpubfs import GraphDefinition,open_session
from multigpubfs.commuting_profiles import compile_commuting_profiles
from multigpubfs.coupled_layers import compile_coupled_layers
from multigpubfs.matrix_coupled_layers import compile_coupled_matrix_layers


def _perm_groups(n, scramble=False):
    k=2+3*n+2
    start=list(range(k));start[-2:]=[19,19]
    moves=[]
    for j in range(n):
        base=2+3*j
        for off in (0,1):
            p=list(range(k));p[0],p[1]=1,0
            i=base+off;p[i],p[i+1]=i+1,i
            if off:p[-2:]=[k-1,k-2]
            moves.append(p)
    if scramble:
        order=list(range(k));Random(32).shuffle(order)
        inv={x:i for i,x in enumerate(order)}
        moves=[[inv[p[x]] for x in order] for p in moves]
        start=[start[x] for x in order]
    return GraphDefinition.permutation(moves,start)


def _matrix_groups(n):
    k=1+2*n
    I=[int(i==j) for i in range(k) for j in range(k)]
    moves=[]
    for j in range(n):
        x=1+2*j;y=x+1
        a=I.copy();a[0]=2
        a[x*k+x]=a[y*k+y]=0;a[x*k+y]=a[y*k+x]=1
        moves.append((a,3))
        a=I.copy();a[0]=2;a[y*k+x]=1
        moves.append((a,3))
    return GraphDefinition.matrix(k,1,moves,[1]+[1,0]*n)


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


def test_noncentral_groups_arbitrary_total_maps():
    rng=Random(63)
    for _ in range(160):
        n=rng.randint(2,4)
        sizes=[rng.randint(2,4) for _ in range(n+1)]
        identity=[tuple(range(d)) for d in sizes]
        common=tuple((x+1)%sizes[0] for x in range(sizes[0]))
        moves=[]
        for f in range(1,n+1):
            choices=[]
            while len(choices)<2:
                p=tuple(rng.randrange(sizes[f]) for _ in range(sizes[f]))
                if p!=identity[f] and p not in choices:choices.append(p)
            for p in choices:
                g=identity.copy();g[0]=common;g[f]=p
                moves.append(tuple(g))
        rows=[[(x,) for x in range(d)] for d in sizes]
        plan=compile_commuting_profiles(rows,moves,None)
        assert plan is not None and plan.component_count==n
        _compare(plan,_oracle(moves,(0,)*len(rows)))


def test_noncommuting_components_permutation_archive(tmp_path):
    g=_perm_groups(3,True)
    p=compile_coupled_layers(g,None)
    assert p is not None and p.central_labels==0 and p.component_count==3
    ref=g.exact_layers(6**3)
    _compare(p,ref)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_permutation"
    assert r.report["coupled_permutation_commutation_components"]==3
    assert r.layer_sizes==list(map(len,ref))
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))


def test_connected_noncommuting_group_polynomial(tmp_path):
    n=24
    g=_perm_groups(n)
    expected=[1]
    for _ in range(n):
        after=[0]*(len(expected)+3)
        for d,c in enumerate(expected):
            for k,m in enumerate((1,2,2,1)):after[d+k]+=c*m
        expected=after
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_permutation"
    assert r.layer_sizes==expected and sum(expected)==6**n
    assert r.report["coupled_permutation_commutation_components"]==n
    assert r.report["coupled_permutation_component_states"]==6*n


def _matrix_reference(n):
    # Independently enumerate one core and use exact two-parity costs.
    tables=defaultdict(lambda:[float("inf")]*2)
    for d,layer in enumerate(_matrix_groups(1).exact_layers(16)):
        for sign,x,y in layer:
            tables[x,y][sign==2]=d
    counts=Counter({(0,float("inf")):1})
    for _ in range(n):
        after=Counter()
        for (a,b),mult in counts.items():
            for c,d in tables.values():
                after[min(a+c,b+d),min(a+d,b+c)]+=mult
        counts=after
    hist=Counter()
    for (a,b),mult in counts.items():
        if a!=float("inf"):hist[a]+=mult
        if b!=float("inf"):hist[b]+=mult
    return [hist[d] for d in range(max(hist)+1)]


def test_noncommuting_components_matrix_and_all_states(tmp_path):
    g=_matrix_groups(3)
    p=compile_coupled_matrix_layers(g)
    assert p.group_commutation_components==(3,)
    ref=g.exact_layers(2*8**3)
    _compare(p,ref)
    assert p.layer_sizes()==tuple(_matrix_reference(3))
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.report["coupled_matrix_group_commutation_components"]==[3]
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))


def test_large_matrix_components(tmp_path):
    n=24
    g=_matrix_groups(n)
    ref=_matrix_reference(n)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.layer_sizes==ref
    assert r.report["coupled_matrix_group_component_states"]==[16*n]
    assert r.report["coupled_matrix_group_commutation_components"]==[n]


def test_one_noncentral_component_separates_from_shared_only_core():
    from multigpubfs.commuting_layers import certified_independence
    from multigpubfs.structural_storage import ProofStorage
    # Shared factor = two hidden variables, encoded as one closed map.
    # First two labels also change a private 3-value coordinate.
    # Last two labels act only on the shared factor.
    shift=tuple((1-x//3)*3+x%3 for x in range(6))
    a=tuple((x//3)*3+((1,0,2)[x%3]) for x in range(6))
    b=tuple((x//3)*3+((0,2,1)[x%3]) for x in range(6))
    moves=((shift,(1,0,2)),(shift,(0,2,1)),(a,(0,1,2)),(b,(0,1,2)))
    rows=[[(x,) for x in range(6)],[(x,) for x in range(3)]]
    cert=certified_independence(moves,ProofStorage(None))
    p=compile_commuting_profiles(rows,moves,None,cert)
    assert p is not None and p.component_count==1 and p.core_states==3
    _compare(p,_oracle(moves,(0,0)))


def _different_shared_maps(n):
    k=1+2*n
    I=[int(i==j) for i in range(k) for j in range(k)]
    moves=[]
    for j in range(n):
        x=1+2*j;y=x+1
        a=I.copy();a[0]=2
        a[x*k+x]=a[y*k+y]=0;a[x*k+y]=a[y*k+x]=1
        moves.append((a,5))
        a=I.copy();a[0]=4;a[x*k+x]=4
        moves.append((a,5))
    return GraphDefinition.matrix(k,1,moves,[1]+[1,2]*n)


def _cyclic_reference(one,n,q,radix):
    # Independent exact root orbit of just one component, indexed by
    # shared phase. Circular min-plus composition is independent of
    # the component solver's predecessor representation.
    phase={pow(radix,i,q):i for i in range(q-1)}
    tables=defaultdict(lambda:[float("inf")]*(q-1))
    for d,layer in enumerate(one.exact_layers(8*(q-1))):
        for common,x,y in layer:
            tables[x,y][phase[common]]=d
    r=q-1
    counts=Counter({(0,)+(float("inf"),)*(r-1):1})
    for _ in range(n):
        nxt=Counter()
        for old,mult in counts.items():
            for cost in tables.values():
                nxt[tuple(min(old[s]+cost[(t-s)%r] for s in range(r)) for t in range(r))]+=mult
        counts=nxt
    hist=Counter()
    for costs,nstates in counts.items():
        for d in costs:
            if d!=float("inf"):
                hist[d]+=nstates
    return [hist[d] for d in range(max(hist)+1)]


def test_distinct_shared_map_classes_proved_by_support_packing(tmp_path):
    n=12
    g=_different_shared_maps(n)
    # All factors have multiple labels, so no singleton exclusive
    # witness exists. Distinct private block supports supply the lower
    # bound that justifies full exact cross-component compositions.
    p=compile_coupled_matrix_layers(g)
    assert p is not None and p.group_commutation_components==(n,)
    expected=_cyclic_reference(_different_shared_maps(1),n,5,2)
    assert p.layer_sizes()==tuple(expected)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.layer_sizes==expected
    assert r.report["coupled_matrix_group_commutation_components"]==[n]
