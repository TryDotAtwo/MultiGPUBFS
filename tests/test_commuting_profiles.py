from math import comb
from random import Random
from multigpubfs import GraphDefinition,open_session
from multigpubfs.commuting_layers import certified_independence
from multigpubfs.commuting_profiles import compile_commuting_profiles
from multigpubfs.structural_storage import ProofStorage
from multigpubfs.matrix_coupled_layers import compile_coupled_matrix_layers


def oracle(moves,root):
    seen={root}; layers=[{root}]
    while True:
        nxt={tuple(m[v] for m,v in zip(g,row)) for row in layers[-1] for g in moves}-seen
        if not nxt:
            return layers
        seen|=nxt;layers.append(nxt)


def powmap(base,k):
    state=tuple(range(len(base)))
    for _ in range(k):
        state=tuple(base[x] for x in state)
    return state


def test_commuting_arbitrary_total_factor_powers():
    rng=Random(209)
    admitted=0
    for _ in range(240):
        labels=rng.randint(2,4)
        # Each label may have one exclusive factor, plus two shared factors.
        bases=[tuple(rng.randrange(d) for _ in range(d))
               for d in [rng.randint(2,5) for _ in range(labels+2)]]
        moves=tuple(dict.fromkeys(tuple(powmap(b,rng.randint(1,4) if f==g or f>=labels else 0)
                    for f,b in enumerate(bases)) for g in range(labels)))
        rows=[[ (x,) for x in range(len(b))] for b in bases]
        cert=certified_independence(moves,ProofStorage(None))
        p=compile_commuting_profiles(rows,moves,None,cert)
        if p is None:
            continue
        admitted+=1
        ref=oracle(moves,(0,)*len(rows))
        assert p.layer_sizes()==tuple(map(len,ref))
        for d,expected in enumerate(ref):
            got=list(p.iter_layer_states(d))
            assert len(got)==len(set(got))==len(expected)
            assert set(got)==expected
    assert admitted>0


def _synchronized_reset(n,duplicate=False):
    k=n+1
    identity=[int(i==j) for i in range(k) for j in range(k)]
    moves=[]
    for j in range(1,k):
        a=identity.copy();a[0]=0;a[j*k+j]=-1
        moves.append((a,0))
        if duplicate:
            moves.append((a.copy(),0))
    return GraphDefinition.matrix(k,1,moves,[1]*k)


def test_single_connected_component_and_duplicate_labels(tmp_path):
    g=_synchronized_reset(6,True)
    p=compile_coupled_matrix_layers(g)
    assert p.group_enumerated_state_counts==(0,)
    assert p.group_exponent_transitions[0]>0
    ref=g.exact_layers(2**6+1)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.layer_sizes==list(map(len,ref))
    for i,expected in enumerate(ref):
        assert set(r.iter_states(i))==set(map(tuple,expected))


def test_large_connected_synchronized_monoid(tmp_path):
    n=40
    g=_synchronized_reset(n)
    counts=[comb(n,d)+(d==2) for d in range(n+1)]
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.layer_sizes==counts
    assert sum(counts)==2**n+1
    assert r.report["coupled_matrix_group_enumerated_states"]==[0]
    assert r.report["coupled_matrix_group_exponent_transitions"][0]>0


def test_distinct_commuting_shared_powers_auto_certificate(tmp_path):
    # Multiplication by two and by four on the shared field coordinate
    # commute but are different immutable maps. There are no private
    # labels, and the common factor actually has three reachable values.
    n=24
    k=n+1
    I=[int(i==j) for i in range(k) for j in range(k)]
    moves=[]
    for j in range(1,k):
        a=I.copy();a[0]=2 if j%2 else 4;a[j*k+j]=6;moves.append((a,7))
    g=GraphDefinition.matrix(k,1,moves,[1]*k)
    # Every sign subset has its parity-weight minimum at one shared
    # rotation. A double application of either label class reaches each
    # other rotation at cost +2; no smaller change preserves all signs.
    expected=[(comb(n,d) if d<=n else 0)+2*(comb(n,d-2) if d>=2 else 0)
              for d in range(n+3)]
    p=compile_coupled_matrix_layers(g)
    assert p is not None and p.group_enumerated_state_counts==(0,)
    assert p.sizes==tuple(expected)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g)
    assert r.layer_sizes==expected
    assert r.execution_backend=="analytic_coupled_matrix"
    assert sum(r.layer_sizes)==3*2**n


def test_noncommuting_shared_actions_are_not_admitted():
    n=12
    rows=[[(x,) for x in range(3)]]+[[(0,),(1,)]]*n
    moves=tuple(((1,0,2) if g%2 else (0,2,1),)+tuple(
        (1,0) if f==g else (0,1) for f in range(n)) for g in range(n))
    # A large private-product lower bound justifies checking nonalias
    # shared compositions; the exact counterexample must decline.
    assert compile_commuting_profiles(rows,moves,None,exact_local_orbits=True) is None


def _noncommuting_core(n):
    k=n+3
    I=[int(i==j) for i in range(k) for j in range(k)]
    moves=[]
    for j in range(1,n+1):
        a=I.copy();a[0]=2;a[j*k+j]=2;moves.append((a,3))
    # Both core labels also move the common sign, but their mixing
    # actions do not commute. The other n labels commute with both.
    a=I.copy();a[0]=2
    a[(n+1)*k+n+1]=a[(n+2)*k+n+2]=0
    a[(n+1)*k+n+2]=a[(n+2)*k+n+1]=1
    moves.append((a,3))
    a=I.copy();a[0]=2;a[(n+2)*k+n+1]=1
    moves.append((a,3))
    return GraphDefinition.matrix(k,1,moves,[1]*(n+2)+[0])


def test_central_subset_with_noncommuting_core_actual_archive(tmp_path):
    n=5
    g=_noncommuting_core(n)
    p=compile_coupled_matrix_layers(g)
    assert p.group_central_labels==(n,)
    assert p.group_core_states[0]>1
    ref=g.exact_layers(16*2**n)
    assert p.sizes==tuple(map(len,ref))
    for d,expected in enumerate(ref):
        assert set(p.iter_layer_states(d))==set(map(tuple,expected))
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.report["coupled_matrix_group_central_labels"]==[n]
    for d,expected in enumerate(ref):
        assert set(r.iter_states(d))==set(map(tuple,expected))


def test_large_noncommuting_core_convolution(tmp_path):
    n=56
    g=_noncommuting_core(n)
    ref=list(map(len,_noncommuting_core(0).exact_layers(16)))
    # Every exclusive sign pattern has exactly its Hamming weight as
    # minimum central power sum; the shared sign acts as a bijection
    # on the core's reachable tuple set (including distance histogram).
    expected=[sum(comb(n,h)*ref[d-h] for h in range(max(0,d-len(ref)+1),min(n,d)+1))
              for d in range(n+len(ref))]
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.layer_sizes==expected
    assert r.report["coupled_matrix_group_central_labels"]==[n]
    assert r.report["coupled_matrix_group_core_states"]==[sum(ref)]


def test_arbitrary_total_core_and_central_maps():
    rng=Random(804)
    for _ in range(180):
        n=rng.randint(2,4)
        sizes=[rng.randint(2,4) for _ in range(n+2)]
        I=[tuple(range(d)) for d in sizes]
        common=tuple(rng.randrange(sizes[0]) for _ in range(sizes[0]))
        # Keep distinct arbitrary exclusive maps and common shared map.
        # The core maps on the last factor need not commute.
        moves=[]
        for j in range(1,n+1):
            a=I.copy();a[0]=common
            a[j]=tuple((x+1)%sizes[j] for x in range(sizes[j]))
            moves.append(tuple(a))
        for _ in range(2):
            a=I.copy();a[0]=common
            a[-1]=tuple(rng.randrange(sizes[-1]) for _ in range(sizes[-1]))
            moves.append(tuple(a))
        moves=tuple(dict.fromkeys(moves))
        rows=[[(x,) for x in range(d)] for d in sizes]
        if common==I[0]:
            continue
        cert=certified_independence(moves,ProofStorage(None))
        plan=compile_commuting_profiles(rows,moves,None,cert)
        assert plan is not None
        ref=oracle(moves,(0,)*len(rows))
        assert plan.sizes==tuple(map(len,ref))
        for d,expected in enumerate(ref):
            got=list(plan.iter_layer_states(d))
            assert len(got)==len(set(got))==len(expected)
            assert set(got)==expected
