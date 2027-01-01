from collections import Counter
from itertools import product
from math import factorial
from random import Random
from multigpubfs import GraphDefinition,open_session
from multigpubfs.commuting_window import compile_commuting_window
from test_commuting_separator_profiles import _edge_resets
from test_commuting_component_profiles import _perm_groups,_matrix_groups


def _brute(graph,targets,dmax):
    ids=dict(zip(targets,range(len(targets))))
    results={}
    minimum=None
    for d in range(dmax+1):
        rows=set()
        for w in product(range(graph.generator_count),repeat=d):
            state=graph.start
            for g in w:state=graph.successor(state,g)
            idx=ids.get(tuple(state))
            if idx is not None:rows.add((w,idx))
        if rows and minimum is None:minimum=d
        if rows:results[d]=rows
    return minimum,results


def _validate(graph,targets,extra):
    indexed=list(enumerate(targets))
    proof=compile_commuting_window(graph,indexed,extra)
    assert proof is not None
    if proof.proof.witness is None:
        assert proof.exact_count==0
        return
    d=proof.proof.witness[0]
    expected,sets=_brute(graph,targets,d+extra)
    assert d==expected
    count=0
    for l in range(d,d+extra+1):
        got=list(proof.candidates(l,lambda:None))
        assert len(got)==len(set(got))
        assert set(got)==sets.get(l,set())
        count+=len(got)
    assert proof.exact_count==count


def _matrix_aliases(g):
    n=g.state_elements
    I=[int(i==j) for i in range(n) for j in range(n)]
    gs=[(a["matrix"],a["modulo"]) for a in g.action["generators"]]
    q=gs[0][1]
    return GraphDefinition.matrix(n,1,[(I,q),gs[0],gs[0],(I,q)]+gs[1:],g.start)


def test_duplicate_labels_loops_and_multiple_targets_exact(tmp_path):
    g=_matrix_aliases(_edge_resets(5))
    targets=[tuple(g.start),tuple(g.successor(g.start,2)),tuple(g.successor(g.start,4))]
    _validate(g,targets,3)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=list(map(list,targets)),goal_mode="window",extra_steps=3)
    assert r.report["backend"]=="analytic_commuting_separator_window"
    _,sets=_brute(g,targets,3)
    got={(tuple(row["generator_ids"]),row["target_index"]) for row in r.iter_paths()}
    assert got==set.union(*sets.values())
    assert r.report["exact_window_word_count"]==len(got)==r.report["path_count"]
    assert r.report["commuting_window_identity_labels"]==2


def test_noncommuting_groups_original_words():
    for g in [_perm_groups(2,True),_matrix_groups(2)]:
        target=tuple(g.successor(g.successor(g.start,0),2))
        _validate(g,[target],2)


def test_noninvertible_unreachable_target_is_not_a_refusal(tmp_path):
    g=_edge_resets(5)
    t=tuple([0,1,1,1,1])
    p=compile_commuting_window(g,[(0,t)],2)
    assert p is not None and p.proof.witness is None and p.exact_count==0
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[list(t)],goal_mode="window",extra_steps=2)
    assert r.report["backend"]=="analytic_commuting_separator_window"
    assert r.status=="UNREACHABLE" and r.report["exact_window_word_count"]==0


def test_large_exact_window_counts_and_bounded_output(tmp_path):
    n=48;k=n//2
    g=_edge_resets(n)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[[0]*n],goal_mode="window",extra_steps=1,max_paths=5)
    # Minimum perfect matching chooses either alternating edge set.
    # At k+1: either repeat one selected edge, or use k+1 distinct
    # edges whose k-1 missing edges form an independent cycle set.
    expected=[{"length":k,"count":2*factorial(k)},
              {"length":k+1,"count":k*(k+1)*factorial(k+1)}]
    assert r.report["backend"]=="analytic_commuting_separator_window"
    assert r.report["d_min"]==k
    assert r.report["commuting_window_lengths"]==expected
    assert r.report["exact_window_word_count"]==sum(x["count"] for x in expected)
    assert r.status=="INCOMPLETE" and r.report["stop_reason"]=="PATH_LIMIT"
    words=list(r.iter_paths())
    assert len(words)==5 and len({tuple(w["generator_ids"]) for w in words})==5
    for row in words:
        state=g.start
        for label in row["generator_ids"]:state=g.successor(state,label)
        assert state==[0]*n


def test_varied_targets_small_exact_windows():
    g=_edge_resets(4)
    rng=Random(23)
    states=[tuple(s) for layer in g.exact_layers(16) for s in layer]
    for _ in range(20):
        goals=rng.sample(states,rng.randint(1,3))
        _validate(g,goals,rng.randint(0,2))


def test_shared_target_prefixes_window_counts():
    g=_edge_resets(24)
    states=[]
    for k in range(32):
        state=g.start
        for label in list(range(0,12,2))+[14+2*j for j in range(5) if k>>j&1]:
            state=g.successor(state,label)
        states.append(tuple(state))
    goals=list(enumerate(dict.fromkeys(states)))
    p=compile_commuting_window(g,goals,2)
    assert p is not None and p.proof.witness[:2]==(6,0)
    assert p.facts["commuting_window_expanded_prefixes"]<len(goals)*24
    assert p.exact_count==sum(row["count"] for row in p.facts["commuting_window_lengths"])


def test_output_byte_and_zero_path_limits_retain_exact_count(tmp_path):
    g=_edge_resets(5)
    expected=compile_commuting_window(g,[(0,(0,)*5)],1).exact_count
    for name,options in [("bytes",dict(max_output_bytes=0)),("paths",dict(max_paths=0))]:
        with open_session(gpus=1,output_root=tmp_path/name) as s:
            r=s.solve(g,targets=[[0]*5],goal_mode="window",extra_steps=1,**options)
        assert r.report["backend"]=="analytic_commuting_separator_window"
        assert r.report["exact_window_word_count"]==expected
        assert r.status=="INCOMPLETE" and r.report["path_count"]==0
        assert r.report["stop_reason"]==("OUTPUT_LIMIT" if name=="bytes" else "PATH_LIMIT")


def test_cluster_window_keeps_worker_command(tmp_path,monkeypatch):
    import socket
    from threading import Thread
    from multigpubfs.cluster import Cluster,Placement,_active
    from multigpubfs.network_control import ControlStore
    from multigpubfs.launch import _PATH_COMPACT,_PATH_SEGMENTED_NEAREST,_PATH_SEGMENTED_WINDOW
    for name in ("MGBFS_NATIVE_DISTRIBUTED_NEAREST",_PATH_COMPACT,_PATH_SEGMENTED_NEAREST,_PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(name,raising=False)
    monkeypatch.setenv("WORLD_SIZE","2")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    stores=[ControlStore("127.0.0.1",port,rank,"commuting-window",5) for rank in range(2)]
    peers=[Cluster(Placement(rank,0,2,"127.0.0.1",port,port+1,port+2,"commuting-window"),
                   stores[rank],tmp_path) for rank in range(2)]
    thread=Thread(target=peers[1].serve);thread.start();token=_active.set(peers[0])
    try:
        with open_session(gpus=2,output_root=tmp_path) as s:
            g=_edge_resets(6)
            r=s.solve(g,targets=[[0]*6],goal_mode="window",extra_steps=1,max_paths=3)
            assert r.report["backend"]=="analytic_commuting_separator_window"
            assert r.report["exact_window_word_count"]==2*factorial(3)+3*4*factorial(4)
            assert r.report["path_count"]==3 and [p.sequence for p in peers]==[0,0]
            assert thread.is_alive()
    finally:
        _active.reset(token);peers[0].stop();thread.join(5)
        for store in stores:store.close()
    assert not thread.is_alive()


def test_window_memory_refusal_does_not_certify_absence(monkeypatch):
    from multigpubfs import structural_storage
    g=_edge_resets(6)
    monkeypatch.setattr(structural_storage,"inventory",lambda:{"available_bytes":1})
    assert compile_commuting_window(g,[(0,(0,)*6)],1) is None


def test_window_length_range_and_compulsory_memory_bound():
    from multigpubfs.graph_definition import I64_MAX
    g=_edge_resets(6);t=(0,)*6
    p=compile_commuting_window(g,[(0,t)],I64_MAX)
    assert p is not None and p.proof.witness[0]==3 and p.exact_count is None
    assert p.facts["commuting_window_length_range"] is False
    assert compile_commuting_window(g,[(0,t)],I64_MAX-3) is None
