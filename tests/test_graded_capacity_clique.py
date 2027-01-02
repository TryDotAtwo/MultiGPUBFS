from itertools import combinations
from random import Random
from time import monotonic
from multigpubfs.graded_permutation import capacity_clique, estimate_word_arena


def brute(caps, peers, target):
    for length in range(1,len(caps)+1):
        for group in combinations(range(len(caps)),length):
            if (sum(caps[i] for i in group)>=target and
                    all(peers[i][j] is True and peers[j][i] is True for i,j in combinations(group,2))):
                return group
    return None


def test_capacity_witness_against_independent_exhaustive_oracle():
    rng=Random(4937)
    for n in range(2,11):
        for _ in range(100):
            caps=[rng.randrange(0,14) for _ in range(n)]
            peers=[[i==j or rng.choice([True,False,None]) for j in range(n)] for i in range(n)]
            target=rng.randrange(1,sum(caps)+2)
            oracle=brute(caps,peers,target)
            greedy=capacity_clique(caps,peers,target)
            proven=capacity_clique(caps,peers,target,deadline=monotonic()+5)
            assert (proven is not None)==(oracle is not None)
            if proven is not None:
                assert sum(caps[i] for i in proven)>=target
                assert all(peers[i][j] is True and peers[j][i] is True for i,j in combinations(proven,2))
            # An expired proof lease buys no search.
            assert capacity_clique(caps,peers,target,deadline=monotonic()-1) is None
    # Ensure independent exact branch-and-bound, not just seeded witnesses,
    # is actually exercised. Dense asymmetric random graphs may rarely
    # contain greedy failures, so generate a separate symmetric family.
    for _ in range(300):
        n=9;caps=[rng.randrange(1,20) for _ in range(n)]
        peers=[[True]*n for _ in range(n)]
        for i,j in combinations(range(n),2):
            peers[i][j]=peers[j][i]=rng.choice([True,False])
        target=rng.randrange(max(caps)+1,sum(caps)+1)
        oracle=brute(caps,peers,target)
        greedy=capacity_clique(caps,peers,target)
        proven=capacity_clique(caps,peers,target,deadline=monotonic()+5)
        assert bool(proven)==bool(oracle)
    # A reproducible counterexample to seeded greedy (found independently
    # with exhaustive weighted-clique maximization, not used by selector).
    caps=[16,15,18,17,9,15,18,17,8,18]
    edges={(0,1),(0,2),(0,5),(0,7),(0,8),(1,2),(1,4),(1,6),(2,4),(2,5),(2,9),
           (3,4),(3,5),(3,6),(3,7),(3,9),(4,5),(5,6),(5,7),(5,8),(6,8),(7,8),(8,9)}
    peers=[[i==j or tuple(sorted((i,j))) in edges for j in range(10)] for i in range(10)]
    assert brute(caps,peers,56)==(0,5,7,8)
    assert capacity_clique(caps,peers,56) is None
    assert capacity_clique(caps,peers,56,deadline=monotonic()+5)=={0,5,7,8}
    assert capacity_clique(caps,peers,57,deadline=monotonic()+5) is None


def test_arena_partial_peer_island_without_fabricating_capacity():
    # Exact scalar word capacity after per-owner fixed bytes and guard.
    fixed=8+8*32+24;guard=128
    caps=[11,11,11,11,11]
    inventory=[dict(free_bytes=fixed+guard+4*c) for c in caps]
    clique={0,2,4}
    peers=[[i==j or i in clique and j in clique for j in range(5)] for i in range(5)]
    plan=estimate_word_arena(30,4,24,600,1.6,inventory,peers,32,guard,deadline=monotonic()+1)
    assert plan["owner_word_ends"]==(10,10,20,20,30)
    assert plan["allocation_bytes"]==(fixed+40,0,fixed+40,0,fixed+40)
    assert all(a<=r["free_bytes"] for a,r in zip(plan["guarded_bytes"],inventory))
    peers[2][4]=False
    assert estimate_word_arena(30,4,24,600,1.6,inventory,peers,32,guard,deadline=monotonic()+1) is None


def test_normal_capacity_planner_uses_verified_clique(monkeypatch):
    from multigpubfs import GraphDefinition,_topspin,gpu_memory
    from math import factorial
    n=15
    rows=[]
    for i in range(n-1):
        move=list(range(n));move[i],move[i+1]=move[i+1],move[i];rows.append(move)
    graph=GraphDefinition.permutation(rows,list(range(n)))
    devices=(2,3,5,7,9)
    island={2,5,9}
    calls=[]
    def actual(devs,env,deadline):
        calls.append(tuple(devs))
        return {(a,b):int(a in island and b in island) for a in devs for b in devs if a!=b}
    monkeypatch.setattr(gpu_memory,"discover_arena_peers",actual)
    inventory=[dict(free_bytes=60<<30) for _ in devices]
    plan=_topspin.graded_permutation_capacity_request(graph,None,{"graded_permutation_pull_v1":True},
        {},devices,inventory,reachable=None,deadline=monotonic()+5)
    assert plan and calls==[devices] and plan["rank_domain"]==factorial(n)
    active=[dev for dev,a,b in zip(devices,(0,*plan["owner_word_ends"]),plan["owner_word_ends"]) if b>a]
    assert set(active)==island
    assert all(a<=r["free_bytes"] for a,r in zip(plan["graded_plan"]["guarded_bytes"],inventory))
