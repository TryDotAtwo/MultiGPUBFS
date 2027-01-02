from random import Random
from itertools import permutations
from pathlib import Path
import importlib.util
from multigpubfs.ternary_sparse_reference import sparse_ternary_layers

def reference(adj,root):
    current={root};seen=set(current);out=[current]
    while True:
        current={u for v in current for u in adj[v]}-seen
        if not current:return out
        out.append(current);seen|=current

def test_capacity_overflow_and_rebuild_never_change_layers():
    rng=Random(5094);overflow=rebuild=push=pull=0
    for n in range(1,81):
        for _ in range(4):
            adj=[set() for v in range(n)]
            for u in range(n):
                for v in range(u,n):
                    if rng.randrange(n+1)==0:adj[u].add(v);adj[v].add(u)
            root=rng.randrange(n);exact=reference(adj,root)
            for cap in (0,1,n//8,n//2,n):
                layers,s=sparse_ternary_layers(adj,root,cap)
                assert layers==exact
                overflow+=s.overflow_layers;rebuild+=s.rebuilt_lists
                push+=s.push_layers;pull+=s.pull_layers
    assert all(v>0 for v in (overflow,rebuild,push,pull))

def test_actual_m2_sparse_work_count():
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    g=module.graph(8,2)
    vertices=sorted(set(permutations(g.start)));idx={v:i for i,v in enumerate(vertices)}
    adj=[tuple({idx[tuple(v[i] for i in m)] for m in g.action["generators"]}) for v in vertices]
    root=idx[tuple(g.start)]
    exact=reference(adj,root)
    baseline,s0=sparse_ternary_layers(adj,root,0,degrees=3)
    assert baseline==exact
    for cap in (1,512,2048,8192):
        actual,s=sparse_ternary_layers(adj,root,cap,degrees=3)
        assert actual==exact and s.push_layers>0
        print(cap,s)
    print("baseline",s0)

def test_archive_replay_and_actual_memory_lease():
    from multigpubfs import _topspin
    from multigpubfs.ternary_sparse_reference import replay_full_domain_counts
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    g=module.graph(15,4)
    caps={"ternary_permutation_pull_v1":True,"ternary_permutation_hybrid_v1":True}
    inv=[dict(free_bytes=12<<30)]
    plan=_topspin.ternary_permutation_capacity_request(g,None,caps,{},[0],inv,
            reachable=None,deadline=None,native="native")
    assert plan["ternary_sparse_entries"]==240059223
    assert plan["ternary_sparse_rank"]==0 and plan["ternary_sparse_id_bytes"]==8
    assert (plan["graded_plan"]["guarded_bytes"][0]+16+
            plan["ternary_sparse_entries"]*8)<=inv[0]["free_bytes"]
    stats,base=replay_full_domain_counts(plan["rank_domain"],module.REFERENCE,3,plan["ternary_sparse_entries"])
    assert (stats.push_layers,stats.pull_layers,stats.overflow_layers,stats.rebuilt_lists)==(64,45,4,4)
    assert (stats.push_edges,stats.pull_neutral,base)==(2535041436,2344626207889,5830048230906)

def test_owner_distributed_lists_preserve_exact_layers_and_do_not_concentrate():
    from multigpubfs.ternary_sparse_reference import sparse_ternary_owned_layers
    rng=Random(7173);overflow=rebuild=push=pull=0
    for n in range(2,81):
        for _ in range(5):
            adj=[set() for v in range(n)]
            for u in range(n):
                for v in range(u,n):
                    if rng.randrange(n+1)==0:adj[u].add(v);adj[v].add(u)
            root=rng.randrange(n);exact=reference(adj,root);degree=max(1,max(map(len,adj)))
            world=rng.randrange(1,8);owner=[rng.randrange(world) for _ in range(n)]
            for scenario in range(3):
                capacities=[rng.randrange(0,1+n//2) for _ in range(world)] if scenario else [n]*world
                layers,s=sparse_ternary_owned_layers(adj,root,owner,capacities,degree=degree)
                assert layers==exact
                overflow+=s.overflow_layers;rebuild+=s.rebuilt_lists
                push+=s.push_layers;pull+=s.pull_layers
    assert all(v>0 for v in (overflow,rebuild,push,pull))

def test_actual_m2_owner_distributed_partition_work():
    from multigpubfs.ternary_sparse_reference import sparse_ternary_owned_layers
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    g=module.graph(8,2);vertices=sorted(set(permutations(g.start)));idx={v:i for i,v in enumerate(vertices)}
    adj=[tuple({idx[tuple(v[i] for i in m)] for m in g.action["generators"]}) for v in vertices]
    root=idx[tuple(g.start)];exact=reference(adj,root)
    words=(len(vertices)+19)//20
    for world in (2,3,5):
        ends=[words*(r+1)//world for r in range(world)]
        owner=[next(r for r,end in enumerate(ends) if v//20<end) for v in range(len(vertices))]
        capacities=[2048//world+r for r in range(world)]
        actual,s=sparse_ternary_owned_layers(adj,root,owner,capacities,degree=3)
        assert actual==exact
        print(world,capacities,s)

def test_mixed_owner_independent_cache_exact():
    from multigpubfs.ternary_sparse_reference import sparse_ternary_mixed_layers
    rng=Random(841119);mixed=scanned=overflow=0
    for n in range(2,81):
        for _ in range(10):
            adj=[set() for v in range(n)]
            for u in range(n):
                for v in range(u,n):
                    if rng.randrange(n+1)==0:adj[u].add(v);adj[v].add(u)
            root=rng.randrange(n);exact=reference(adj,root);degree=max(1,max(map(len,adj)))
            world=rng.randrange(1,8);owner=[rng.randrange(world) for _ in range(n)]
            for scenario in range(4):
                capacities=[rng.randrange(0,1+n//2) for _ in range(world)] if scenario else [n]*world
                layers,s,m,sc=sparse_ternary_mixed_layers(adj,root,owner,capacities,degree=degree)
                assert layers==exact
                mixed+=m;scanned+=sc;overflow+=s.overflow_layers
    print("mixed, scanned sources, overflow",mixed,scanned,overflow)
    assert mixed and scanned and overflow

def test_mixed_actual_m2_heterogeneous_memory():
    from multigpubfs.ternary_sparse_reference import sparse_ternary_mixed_layers,sparse_ternary_owned_layers
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    g=module.graph(8,2);vertices=sorted(set(permutations(g.start)));idx={v:i for i,v in enumerate(vertices)}
    adj=[tuple({idx[tuple(v[i] for i in m)] for m in g.action["generators"]}) for v in vertices]
    root=idx[tuple(g.start)];exact=reference(adj,root)
    words=(len(vertices)+19)//20
    for world in (2,3,5):
        ends=[words*(r+1)//world for r in range(world)]
        owner=[next(r for r,end in enumerate(ends) if v//20<end) for v in range(len(vertices))]
        capacities=[(2048//world)*(r+1) for r in range(world)]
        capacities[world//2]=0
        actual,old=sparse_ternary_owned_layers(adj,root,owner,capacities,degree=3)
        assert actual==exact
        actual,s,m,sc=sparse_ternary_mixed_layers(adj,root,owner,capacities,degree=3)
        assert actual==exact and m and sc
        print(world,capacities,old,s,m,sc)
