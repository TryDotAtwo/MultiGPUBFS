from random import Random
from multigpubfs import GraphDefinition,open_session
from multigpubfs.commuting_nearest import compile_commuting_nearest
from test_commuting_separator_profiles import _edge_resets
from test_commuting_component_profiles import _perm_groups,_matrix_groups


def _distances(graph,cap):
    return {tuple(state):d for d,layer in enumerate(graph.exact_layers(cap)) for state in layer}


def _verify(graph,proof,targets,distances):
    assert proof is not None
    choices=[(distances[t],i,t) for i,t in targets if t in distances]
    if not choices:
        assert proof.witness is None
        return
    d,i,t,labels=proof.witness
    assert (d,i,t)==min(choices)
    assert len(labels)==d
    state=graph.start
    for g in labels:
        assert 0<=g<graph.generator_count
        state=graph.successor(state,g)
    assert tuple(state)==t


def test_multiple_targets_and_unreachable_inside_local_domains():
    rng=Random(117)
    g=_edge_resets(7,True)
    dist=_distances(g,2**7)
    for _ in range(70):
        goals=[]
        for i in range(rng.randint(1,5)):
            t=tuple(rng.randrange(2) for _ in range(7))
            goals.append((i,t))
        _verify(g,compile_commuting_nearest(g,goals),goals,dist)
    # An isolated reset is locally valid but not globally reachable.
    t=tuple([0]+[1]*6)
    proof=compile_commuting_nearest(g,[(0,t)])
    assert proof is not None and proof.witness is None


def test_original_duplicate_labels_and_stable_tie(tmp_path):
    g=_edge_resets(8)
    gens=[(a["matrix"],a["modulo"]) for a in g.action["generators"]]
    I=[int(i==j) for i in range(8) for j in range(8)]
    graph=GraphDefinition.matrix(8,1,[(I,0),gens[0],gens[0]]+gens[1:],[1]*8)
    first=tuple(graph.successor(graph.start,1))
    second=tuple(graph.successor(graph.start,3))
    goals=[(0,second),(1,first)]
    _verify(graph,compile_commuting_nearest(graph,goals),goals,_distances(graph,2**8))
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(graph,targets=[list(second),list(first)])
    assert r.report["d_min"]==1
    out=list(r.iter_paths())
    assert len(out)==1 and out[0]["target_index"]==0


def test_noncommuting_component_shortest_word_and_original_positions():
    rng=Random(35)
    for graph,cap in [(_perm_groups(3,True),6**3),(_matrix_groups(3),2*8**3)]:
        dist=_distances(graph,cap)
        states=list(dist)
        for _ in range(30):
            goals=list(enumerate(rng.sample(states,3)))
            _verify(graph,compile_commuting_nearest(graph,goals),goals,dist)


def test_public_large_nearest_no_full_orbit(tmp_path):
    n=64
    g=_edge_resets(n)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[[0]*n])
    assert r.report["backend"]=="analytic_commuting_separator_path"
    assert r.report["d_min"]==n//2 and r.report["status"]=="COMPLETE"
    assert r.report["commuting_path_peak_domain"]==4
    word=list(r.iter_paths())[0]["generator_ids"]
    state=g.start
    for label in word:state=g.successor(state,label)
    assert state==[0]*n


def test_public_exact_unreachability(tmp_path):
    n=10
    g=_edge_resets(n)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[[0]+[1]*(n-1)])
    assert r.report["backend"]=="analytic_commuting_separator_path"
    assert r.report["status"]=="UNREACHABLE"
    assert not list(r.iter_paths())


def test_cluster_coordinator_keeps_worker_command(tmp_path,monkeypatch):
    import socket
    from threading import Thread
    from multigpubfs.cluster import Cluster,Placement,_active
    from multigpubfs.network_control import ControlStore
    from multigpubfs.launch import _PATH_COMPACT,_PATH_SEGMENTED_NEAREST,_PATH_SEGMENTED_WINDOW
    for name in ("MGBFS_NATIVE_DISTRIBUTED_NEAREST",_PATH_COMPACT,_PATH_SEGMENTED_NEAREST,_PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(name,raising=False)
    monkeypatch.setenv("WORLD_SIZE","2")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    stores=[ControlStore("127.0.0.1",port,rank,"commuting-nearest",5) for rank in range(2)]
    peers=[Cluster(Placement(rank,0,2,"127.0.0.1",port,port+1,port+2,"commuting-nearest"),
                   stores[rank],tmp_path) for rank in range(2)]
    thread=Thread(target=peers[1].serve)
    thread.start()
    token=_active.set(peers[0])
    try:
        with open_session(gpus=2,output_root=tmp_path) as s:
            g=_edge_resets(12)
            r=s.solve(g,targets=[[0]*12])
            assert r.report["backend"]=="analytic_commuting_separator_path"
            assert r.report["d_min"]==6
            assert [p.sequence for p in peers]==[0,0]
            assert thread.is_alive()
    finally:
        _active.reset(token)
        peers[0].stop()
        thread.join(5)
        for store in stores:store.close()
    assert not thread.is_alive()


def test_deadline_and_memory_decline_are_not_unreachability(tmp_path,monkeypatch):
    from time import perf_counter
    from multigpubfs.path_search import _select_analytic_path
    from multigpubfs import structural_storage
    g=_edge_resets(8)
    goal=tuple([0]*8)
    monkeypatch.setattr(structural_storage,"inventory",lambda:{"available_bytes":1})
    assert compile_commuting_nearest(g,[(0,goal)]) is None
    _,opts,_=_select_analytic_path(g,"nearest",1e-9,perf_counter()-1,
                                   tune="auto",native_requested=False,
                                   targets=[goal],target_count=1)
    assert opts=={"_selection_timed_out":True}


def test_shared_target_prefixes_and_exact_tie():
    g=_edge_resets(32)
    targets=[]
    for k in range(32):
        state=g.start
        for label in list(range(0,16,2))+[18+2*j for j in range(5) if k>>j&1]:
            state=g.successor(state,label)
        targets.append(tuple(state))
    goals=list(enumerate(dict.fromkeys(targets)))
    p=compile_commuting_nearest(g,goals)
    assert p is not None and p.witness[:2]==(8,0)
    assert p.facts["commuting_path_target_trie_nodes"]<len(goals)*32
    assert p.facts["commuting_path_expanded_prefixes"]<len(goals)*32
