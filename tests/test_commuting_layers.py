from itertools import product
from random import Random
from multigpubfs.commuting_layers import alias_independence, certified_independence, exact_joined_layers
from multigpubfs.structural_storage import ProofStorage


def oracle(moves, root):
    seen = {root}
    layers = [{root}]
    while True:
        new = {tuple(m[x] for m,x in zip(g,s)) for s in layers[-1] for g in moves} - seen
        if not new:
            return layers
        seen |= new
        layers.append(new)


def verify(moves, root):
    cert = certified_independence(moves, ProofStorage(None))
    got, count = exact_joined_layers(moves,root,ProofStorage(None),cert)
    ref = oracle(moves,root)
    assert list(map(set,got)) == ref
    assert count <= len(moves)*sum(map(len,ref))
    for i,a in enumerate(moves):
        for j,b in enumerate(moves):
            if i==j:
                continue
            expect = all(all(p[q[x]]==q[p[x]] for x in range(len(p)))
                         for p,q in zip(a,b))
            assert bool(cert[i] & (1<<j)) == expect
    alias = alias_independence(moves, ProofStorage(None))
    assert all(a & ~b == 0 for a,b in zip(alias,cert))
    got,_ = exact_joined_layers(moves,root,ProofStorage(None),alias)
    assert list(map(set,got)) == ref
    return count, sum(map(len,ref))


def test_arbitrary_total_maps():
    rng = Random(521)
    for _ in range(320):
        sizes = [rng.randint(2,5) for _ in range(rng.randint(1,3))]
        moves = [tuple(tuple(rng.randrange(n) for _ in range(n)) for n in sizes)
                 for _ in range(rng.randint(1,6))]
        verify(moves, (0,)*len(sizes))


def test_all_two_state_maps_including_noninjective():
    maps = list(product(range(2),repeat=2))
    moves = list(product(maps,repeat=2))
    for i,a in enumerate(moves):
        for b in moves[i:]:
            verify([a,b],(0,0))


def test_overlapping_commuting_translations():
    # Every generator changes shared coordinates. No assumption of
    # inverses or free group actions is used by the solver.
    sizes = (7,9)
    moves = [tuple(tuple((x+a)%n for x in range(n)) for n,a in zip(sizes, shifts))
             for shifts in [(1,1),(2,3),(3,2),(4,4),(0,5)]]
    count, states = verify(moves,(0,0))
    assert states==63 and count < len(moves)*states


def test_alias_certificate_is_sound_and_skips_overlapping_basis():
    from multigpubfs.commuting_layers import alias_independence
    from multigpubfs.matrix_coupled_layers import _JoinedLocalLayers
    # Local nontrivial aliases are shared by all generators.
    n=10
    moves=[tuple((1,0) if i==j or j==0 else (0,1) for j in range(n))
           for i in range(n)]
    storage=ProofStorage(None)
    cert=alias_independence(moves,storage)
    assert all(m.bit_count()==n-1 for m in cert)
    plan=_JoinedLocalLayers([[(0,),(1,)]]*n,moves,ProofStorage(None))
    assert list(map(set,plan.layers))==oracle(moves,(0,)*n)
    assert plan.label_applications==2*(2**n-1)
    # Conjugate arrival order does not alter layer sets.
    rng=Random(12)
    for _ in range(100):
        rng.shuffle(moves)
        cert=alias_independence(moves,ProofStorage(None))
        layers,_=exact_joined_layers(moves,(0,)*n,ProofStorage(None),cert)
        assert tuple(map(len,layers))==plan.sizes


def test_public_matrix_route_noninvertible_shared_maps(tmp_path):
    from multigpubfs import GraphDefinition, open_session
    n=6
    k=n+3
    identity=[int(i==j) for i in range(k) for j in range(k)]
    moves=[]
    for j in range(1,n+1):
        a=identity.copy();a[0]=0;a[j*k+j]=-1
        moves.append((a,0))
    a=identity.copy()
    a[(n+1)*k+n+1]=a[(n+2)*k+n+2]=0
    moves.append((a,0))
    graph=GraphDefinition.matrix(k,1,moves,[1]*k)
    ref=graph.exact_layers(2*(2**n+1))
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.bfs(graph,save_all_states=True)
    assert result.execution_backend=="analytic_coupled_matrix"
    assert result.layer_sizes==list(map(len,ref))
    assert result.report["coupled_matrix_group_label_applications"][0] < n*(2**n+1)
    for d,expected in enumerate(ref):
        assert set(result.iter_states(d))==set(map(tuple,expected))
