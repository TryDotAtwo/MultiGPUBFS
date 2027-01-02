"""Independent exact controls for partially synchronized deterministic maps."""
from collections import Counter
from random import Random
from math import comb

from multigpubfs import GraphDefinition, open_session
from multigpubfs.matrix_coupled_layers import compile_coupled_matrix_layers
from multigpubfs.coupled_layers import _advance


def _reset_product(n, modulus=5, reset=4):
    m = n + 1
    identity = [int(i == j) for i in range(m) for j in range(m)]
    moves = []
    for i in range(n):
        a = identity.copy()
        a[i*m+n] = 1
        moves.append((a, modulus))
    a = identity.copy()
    for i in range(n):
        a[i*m+i] = 0
        a[i*m+n] = reset
    moves.extend(((a, modulus), (a, modulus), (identity, modulus)))
    return GraphDefinition.matrix(m, 1, moves, [0]*n+[1])


def _oracle(graph, plan, capacity):
    exact = graph.exact_layers(capacity)
    assert plan.layer_sizes() == tuple(map(len, exact))
    for d, rows in enumerate(exact):
        got = list(plan.iter_layer_states(d))
        assert len(got) == len(set(got)) == len(rows)
        assert set(got) == set(map(tuple, rows))


def _assert_reset_routes(profiles,enumerated,receipts,groups,q):
    for p,e,r,n in zip(profiles,enumerated,receipts,groups,strict=True):
        if r.get("selected"):
            assert p==0 and e==r["representatives"]==comb(n+q-1,q-1)
            assert r["multiplicities"]==[n]
        else:assert p==2 and e==0


def test_noninjective_profile_uses_cheapest_preimage():
    # Both sources merge, and the last source does not have the minimum.
    assert _advance((1, 4, 2), (0, 0, 1), ((), (), ()), lambda: None) == (1, 2, float("inf"))


def test_actual_api_counts_and_full_archive(tmp_path):
    graph = _reset_product(4)
    plan = compile_coupled_matrix_layers(graph)
    assert plan.factor_state_counts == (5,)*4
    _assert_reset_routes(plan.group_profile_counts, plan.group_enumerated_state_counts,
                         plan.group_profile_quotient,[4],5)
    _oracle(graph, plan, 625)
    with open_session(gpus=1, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)
    assert result.execution_backend == "analytic_coupled_matrix"
    assert result.layer_sizes == list(plan.layer_sizes())
    for d, size in enumerate(result.layer_sizes):
        assert len(set(result.iter_states(d))) == size
        assert set(result.iter_states(d)) == set(plan.iter_layer_states(d))


def test_large_partial_synchrony_counts_without_global_states(tmp_path):
    n = 20
    graph = _reset_product(n)
    # Independent DP on the two known route lengths. Last reset discards
    # all earlier work, so no shared word with two resets can be shorter.
    pairs = Counter({(0,0):1})
    for _ in range(n):
        following = Counter()
        for (a,b), weight in pairs.items():
            for x in range(5):
                following[a+x,b+(x-4)%5] += weight
        pairs = following
    expected = Counter()
    for (a,b), weight in pairs.items():
        expected[min(a,1+b)] += weight
    expected = [expected[d] for d in range(max(expected)+1)]
    with open_session(gpus=1, output_root=tmp_path) as session:
        result = session.bfs(graph)
    assert result.execution_backend == "analytic_coupled_matrix"
    assert result.layer_sizes == expected
    assert sum(expected) == 5**n
    _assert_reset_routes(result.report["coupled_matrix_group_profiles"],
        result.report["coupled_matrix_group_enumerated_states"],
        result.report["coupled_matrix_group_profile_quotient"],[n],5)
    assert len(expected)-1<=result.report["coupled_matrix_distance_upper_bound"]<=4*n
    assert result.report["coupled_matrix_factor_states"] == [5]*n


def test_mixed_modulus_and_exceptional_root():
    # The 3-modulus action affects both rows through reduction although
    # its written coefficients are diagonal. The 5-modulus private moves
    # are identity on the other row after canonicalization.
    for start in ([0, 4, 1], [-1, 0, 1]):
        graph = GraphDefinition.matrix(3,1,[
            ([1,0,1,0,1,0,0,0,1],5),
            ([1,0,0,0,1,1,0,0,1],5),
            ([1,0,0,0,1,0,0,0,1],3),
            ([0,0,2,0,0,1,0,0,1],5),
        ],start)
        plan = compile_coupled_matrix_layers(graph)
        assert plan is not None
        # The label's actual reachable support, not just its root change,
        # connects the two factors.
        assert len(plan.group_state_counts) == 1
        _oracle(graph, plan, 30)


def test_many_directed_physical_controls():
    rng = Random(8127)
    accepted = 0
    for trial in range(120):
        n = 2 + trial%2
        m = n+1
        q = 2 + trial%3
        identity = [int(i==j) for i in range(m) for j in range(m)]
        moves = []
        for i in range(n):
            a = identity.copy();a[i*m+n] = 1
            moves.append((a,q))
        # Noninvertible resets, signed-word overflow, directed maps, and
        # unequal moduli. Each private increment has the larger modulus.
        for _ in range(2):
            a = identity.copy()
            for i in range(n):
                a[i*m+i] = rng.choice([0,1,-1,2,(1<<63)-1])
                a[i*m+n] = rng.randrange(-q,q+1)
            moves.append((a,rng.randint(2,q)))
        graph = GraphDefinition.matrix(m,1,moves,[rng.randrange(q) for _ in range(n)]+[1])
        plan = compile_coupled_matrix_layers(graph)
        if plan is None:
            # Some random shared maps are identity on every factor, so
            # the positive-uniform independent route may be preferable.
            continue
        _oracle(graph,plan,q**n)
        accepted += 1
    assert accepted == 120


def test_arbitrary_local_width_and_word_semantics():
    # Two independently controlled two-row factors, each with a shared reset
    # into a different rank-one configuration. Word multiplication remains
    # literal; the local orbits are finite despite the 64-bit ambient ring.
    n = 5
    I = [int(i==j) for i in range(n) for j in range(n)]
    moves = []
    for i in (0,2):
        a=I.copy()
        a[i*n+i]=a[(i+1)*n+i+1]=0
        a[i*n+i+1]=a[(i+1)*n+i]=1
        moves.append((a,0))
    reset=I.copy()
    for i in range(4):
        reset[i*n+i]=0
        reset[i*n+4]=(-1 if i%2 else (1<<63)-1)
    moves.append((reset,0))
    graph=GraphDefinition.matrix(n,2,moves,[0,1,1,0,0,2,2,0,1,-1])
    plan=compile_coupled_matrix_layers(graph)
    assert plan is not None
    _oracle(graph,plan,100)


def test_dense_blocks_with_arbitrary_directed_actions():
    rng=Random(5119)
    accepted=0
    for trial in range(60):
        q=2+trial%2
        n=4
        identity=[int(i==j) for i in range(n) for j in range(n)]
        moves=[]
        for start in (0,2):
            a=identity.copy()
            a[start*n+start]=a[(start+1)*n+start+1]=0
            a[start*n+start+1]=a[(start+1)*n+start]=1
            moves.append((a,q))
        for _ in range(2):
            a=[0]*(n*n)
            for i in range(n):
                for j in range(2*(i//2),2*(i//2)+2):
                    a[i*n+j]=rng.randrange(-q,q+1)
            moves.append((a,q))
        graph=GraphDefinition.matrix(n,1,moves,[1,0,1,0])
        plan=compile_coupled_matrix_layers(graph)
        if plan is None:
            continue
        _oracle(graph,plan,q**n)
        accepted+=1
    assert accepted == 60


def test_cluster_coordinator_analytic_keeps_worker_sequence(tmp_path, monkeypatch):
    import socket
    from threading import Thread
    from multigpubfs.cluster import Cluster, Placement, _active
    from multigpubfs.network_control import ControlStore

    monkeypatch.setenv("WORLD_SIZE","2")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    stores=[ControlStore("127.0.0.1",port,rank,"coupled-matrix",5) for rank in range(2)]
    peers=[Cluster(Placement(rank,0,2,"127.0.0.1",port,port+1,port+2,"coupled-matrix"),
                   stores[rank],tmp_path) for rank in range(2)]
    thread=Thread(target=peers[1].serve)
    thread.start()
    token=_active.set(peers[0])
    try:
        with open_session(gpus=2,output_root=tmp_path) as session:
            graph=_reset_product(4)
            result=session.bfs(graph,save_all_states=True)
            assert result.execution_backend=="analytic_coupled_matrix"
            assert [p.sequence for p in peers]==[0,0]
            _oracle(graph,compile_coupled_matrix_layers(graph),625)
            assert sum(result.layer_sizes)==625
            assert thread.is_alive()
    finally:
        _active.reset(token)
        peers[0].stop()
        thread.join(5)
        for s in stores:
            s.close()
    assert not thread.is_alive()

def test_witnessed_all_shared_labels_decline_before_local_enumeration(monkeypatch):
    # Both blocks have identical rooted labeled physical programs, so
    # only one factor exists. No repeated local closure is worthwhile.
    g=GraphDefinition.matrix(2,1,[([0,0,0,0],5),([2,0,0,2],5)],[1,1])
    def inadmissible(*args):
        raise AssertionError("local orbit should not be enumerated")
    monkeypatch.setattr("multigpubfs.matrix_coupled_layers._local_maps",inadmissible)
    assert compile_coupled_matrix_layers(g) is None


def _reset_groups(groups,q=5):
    n=sum(groups)
    m=n+1
    identity=[int(i==j) for i in range(m) for j in range(m)]
    moves=[]
    offset=0
    for width in groups:
        for i in range(offset,offset+width):
            a=identity.copy()
            a[i*m+n]=1
            moves.append((a,q))
        a=identity.copy()
        for i in range(offset,offset+width):
            a[i*m+i]=0
            a[i*m+n]=q-1
        moves.append((a,q))
        offset+=width
    return GraphDefinition.matrix(m,1,moves,[0]*n+[1])


def _reset_group_histogram(width,q):
    pairs=Counter({(0,0):1})
    for _ in range(width):
        new=Counter()
        for (a,b),weight in pairs.items():
            for x in range(q):
                new[a+x,b+(x-q+1)%q]+=weight
        pairs=new
    counts=Counter()
    for (a,b),weight in pairs.items():
        counts[min(a,b+1)]+=weight
    return counts


def test_independent_shared_catalogues_never_multiply_profiles(tmp_path,monkeypatch):
    q=5
    groups=[8,8,8,8]
    graph=_reset_groups(groups,q)
    counts=Counter({0:1})
    for width in groups:
        expected=_reset_group_histogram(width,q)
        new=Counter()
        for i,a in counts.items():
            for j,b in expected.items():
                new[i+j]+=a*b
        counts=new
    import multigpubfs.matrix_coupled_layers as module
    original=module.compile_coupled_matrix_layers
    calls=[]
    def counted(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    monkeypatch.setattr(module,"compile_coupled_matrix_layers",counted)
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.bfs(graph)
    assert len(calls)==1
    assert result.execution_backend=="analytic_coupled_matrix"
    assert result.layer_sizes==[counts[i] for i in range(max(counts)+1)]
    assert sum(counts.values())==q**sum(groups)
    _assert_reset_routes(result.report["coupled_matrix_group_profiles"],
        result.report["coupled_matrix_group_enumerated_states"],
        result.report["coupled_matrix_group_profile_quotient"],groups,q)
    assert result.report["coupled_matrix_profiles"]==sum(result.report["coupled_matrix_group_profiles"])


def test_exact_group_archive_iterates_original_interleaved_positions(tmp_path):
    graph=_reset_groups([2,3],3)
    # Scramble physical rows (and the constant anchor) without changing
    # labels. The report's state decoder cannot assume contiguous groups.
    order=[4,0,5,2,1,3]
    start=[graph.start[i] for i in order]
    gens=[([g["matrix"][i*6+j] for i in order for j in order],g["modulo"])
          for g in graph.action["generators"]]
    graph=GraphDefinition.matrix(6,1,gens,start)
    plan=compile_coupled_matrix_layers(graph)
    _assert_reset_routes(plan.group_profile_counts,plan.group_enumerated_state_counts,
                         plan.group_profile_quotient,[3,2],3)
    _oracle(graph,plan,3**5)
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.bfs(graph,save_all_states=True)
    assert result.execution_backend=="analytic_coupled_matrix"
    assert result.layer_sizes==list(plan.layer_sizes())
    for d in range(len(result.layer_sizes)):
        assert set(result.iter_states(d))==set(plan.iter_layer_states(d))


def test_pure_synchronized_groups_are_independent_even_without_private_moves():
    # Two disjoint shared steps, no label is private on an individual
    # dependency factor. Synchronized pairs are not a Cartesian product
    # *within* each pair. Word arithmetic is intentionally non-field.
    graph=GraphDefinition.matrix(4,1,[
        ([-1,0,0,0, 0,-1,0,0, 0,0,1,0, 0,0,0,1],0),
        ([1,0,0,0, 0,1,0,0, 0,0,0,0, 0,0,0,0],0),
    ],[1,2,3,4])
    plan=compile_coupled_matrix_layers(graph)
    assert plan.group_state_counts==(2,2)
    assert plan.factor_state_counts==(2,2,2,2)
    assert plan.group_enumerated_state_counts==(0,0)
    assert plan.group_profile_counts==(0,0)
    assert plan.layer_sizes()==(1,2,1)
    _oracle(graph,plan,4)


def test_pure_and_profile_components_compose_without_global_enumeration():
    # Four active rows plus a frozen anchor. One partial-synchrony group
    # and one pure shared group. The second uses its exact tail/cycle.
    n=5
    I=[int(i==j) for i in range(n) for j in range(n)]
    moves=[]
    for i in (0,1):
        a=I.copy();a[i*n+i]=-1;moves.append((a,0))
    a=I.copy()
    for i in (0,1):
        a[i*n+i]=0;a[i*n+4]=0
    moves.append((a,0))
    a=I.copy()
    for i in (2,3):
        a[i*n+i]=-1
    moves.append((a,0))
    graph=GraphDefinition.matrix(n,1,moves,[1,2,3,4,1])
    plan=compile_coupled_matrix_layers(graph)
    assert plan.group_state_counts==(5,2)
    assert plan.group_enumerated_state_counts[1]==0
    if plan.group_profile_quotient[0].get("selected"):
        assert plan.group_enumerated_state_counts[0]==4
        assert plan.group_profile_quotient[0]["representatives"]==4
    else:assert plan.group_enumerated_state_counts[0]==0
    _oracle(graph,plan,18)


def test_synchronized_single_map_arbitrary_numbering_and_tail_period():
    from math import lcm
    from multigpubfs.matrix_coupled_layers import _SynchronizedSingleMapLayers
    from multigpubfs.structural_storage import ProofStorage
    rng=Random(9187)
    for _ in range(25):
        shapes=tuple((rng.randrange(4),rng.randrange(1,6)) for _ in range(3))
        rows=[];moves=[]
        for mu,p in shapes:
            n=mu+p
            order=[0]+rng.sample(list(range(1,n)),n-1)
            a=[None]*n
            for i,x in enumerate(order):
                a[x]=order[i+1] if i+1<n else order[mu]
            rows.append(tuple((f,) for f in range(n)))
            moves.append(tuple(a))
        plan=_SynchronizedSingleMapLayers(rows,moves,ProofStorage(None))
        x=(0,)*len(rows);seen=set();d=0
        while x not in seen:
            assert list(plan.iter_layer_states(d))==[x]
            seen.add(x);d+=1
            x=tuple(m[v] for m,v in zip(moves,x))
        assert d==max(mu for mu,_ in shapes)+lcm(*(p for _,p in shapes))
        assert plan.layer_sizes()==(1,)*d
        assert plan.enumerated_states==0
        assert list(plan.iter_layer_states(d))==[]


def test_synchronized_single_map_coprime_periods_without_joined_orbit():
    from math import prod
    from multigpubfs.matrix_coupled_layers import _SynchronizedSingleMapLayers
    from multigpubfs.structural_storage import ProofStorage
    periods=(3,5,7,11,13)
    mu=(0,1,2,3,4)
    lengths=[a+b for a,b in zip(mu,periods)]
    rows=[tuple((i,) for i in range(n)) for n in lengths]
    moves=tuple(tuple(range(1,n))+(a,) for a,n in zip(mu,lengths))
    p=_SynchronizedSingleMapLayers(rows,moves,ProofStorage(None))
    assert p.domain==max(mu)+prod(periods)
    assert p.cross_orbit["local_state_visits"]==sum(lengths)
    assert p.enumerated_states==0
    for d in (0,1,7,p.domain-1):
        assert list(p.iter_layer_states(d))==[tuple(d if d<a else a+(d-a)%b for a,b in zip(mu,periods))]


def test_layer_product_piecewise_constant_and_dense():
    from multigpubfs.workload_geometry import _convolve_layers
    rng=Random(7521)
    for i in range(30):
        if i%2:
            a=[rng.randrange(1,100) for _ in range(rng.randrange(2,80))]
            b=[v for v in (1,9,3,0,2) for _ in range(rng.randrange(3,30))]
        else:
            a=[rng.randrange(1,100) for _ in range(rng.randrange(2,30))]
            b=[rng.randrange(1,100) for _ in range(rng.randrange(2,30))]
        expected=[0]*(len(a)+len(b)-1)
        for j,x in enumerate(a):
            for k,y in enumerate(b):expected[j+k]+=x*y
        assert _convolve_layers(a,b)==expected
        assert _convolve_layers(b,a)==expected


def test_two_disjoint_synchronized_cycles_no_joint_enumeration():
    from math import prod
    periods=(3,5,7,11,13);w=sum(periods);n=2*w
    seed=[0]*n
    moves=[]
    for group in range(2):
        a=[int(i==j) for i in range(n) for j in range(n)]
        offset=group*w
        for p in periods:
            seed[offset]=1
            for j in range(p):
                a[(offset+j)*n+offset+j]=0
                a[(offset+j)*n+offset+(j-1)%p]=1
            offset+=p
        moves.append((a,0))
    g=GraphDefinition.matrix(n,1,moves,seed)
    plan=compile_coupled_matrix_layers(g)
    m=prod(periods)
    assert plan.domain==m*m
    assert plan.group_enumerated_state_counts==(0,0)
    assert plan.layer_sizes()==tuple(range(1,m+1))+tuple(range(m-1,0,-1))
    d=3
    expected=set()
    for i in range(d+1):
        v=list(seed)
        for label,reps in ((0,i),(1,d-i)):
            for _ in range(reps):v=g.successor(v,label)
        expected.add(tuple(v))
    assert set(plan.iter_layer_states(d))==expected
