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

def test_exact_encoded_previous_snapshots_independent_of_arena_mutation():
    from multigpubfs.ternary_sparse_reference import sparse_ternary_mixed_layers
    rng=Random(82911);snapshots=mixed=0
    for n in range(2,101):
        for _ in range(12):
            adj=[set() for _ in range(n)]
            for u in range(n):
                for v in range(u,n):
                    if rng.randrange(n+1)==0:adj[u].add(v);adj[v].add(u)
            root=rng.randrange(n);exact=reference(adj,root)
            world=rng.randrange(1,8);owner=[rng.randrange(world) for _ in range(n)]
            capacities=[rng.randrange(1+max(1,n//world//3)) for r in range(world)]
            id_bytes=4
            actual,stats,m,sc,s=sparse_ternary_mixed_layers(adj,root,owner,capacities,
                degree=max(1,max(map(len,adj))),snapshot_budget=[c*id_bytes for c in capacities])
            assert actual==exact
            snapshots+=s;mixed+=m
    print("encoded compressed layers",snapshots,"mixed",mixed)
    assert snapshots>0 and mixed>0

def test_previous_snapshot_full_actual_m2_histogram():
    from multigpubfs import _topspin
    from multigpubfs.ternary_sparse_reference import replay_previous_snapshot_counts,replay_full_domain_counts
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    plan=_topspin.ternary_permutation_capacity_request(module.graph(15,4),None,
            {"ternary_permutation_pull_v1":True,"ternary_permutation_hybrid_v1":True,
             "ternary_permutation_dihedral_move_bytes":3},{},[0],[dict(free_bytes=12<<30)],
            reachable=None,deadline=None,native="native")
    assert plan["ternary_dihedral"] and plan["rank_domain"]==sum(module.REFERENCE)
    capacity=plan["ternary_sparse_entries"];id_bytes=plan["ternary_sparse_id_bytes"]
    assert plan["graded_plan"]["guarded_bytes"][0]+capacity*id_bytes+16<=12<<30
    old,_=replay_full_domain_counts(plan["rank_domain"],module.REFERENCE,3,capacity)
    for tile_limit in (1,32,100000):
        new,snapshot_layers,peak=replay_previous_snapshot_counts(plan["rank_domain"],module.REFERENCE,3,capacity,id_bytes,tile_limit)
        assert new.push_layers==len(module.REFERENCE)-1 and new.pull_layers==0
        assert snapshot_layers==old.pull_layers==45
        print("guarded base",plan["graded_plan"]["guarded_bytes"][0],"ring",capacity*id_bytes,
              "tiles at most",tile_limit,"peak",peak,"old",old,"new",new)

def test_chunk_bound_actual_m2_peak_and_aggregate_padding():
    from multigpubfs.ternary_sparse_reference import previous_chunk_bound,minimum_previous_chunk_words
    from multigpubfs import _topspin
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    plan=_topspin.ternary_permutation_capacity_request(module.graph(15,4),None,
            {"ternary_permutation_pull_v1":True,"ternary_permutation_hybrid_v1":True,
             "ternary_permutation_dihedral_move_bytes":3},{},[0],[dict(free_bytes=12<<30)],
            reachable=None,deadline=None,native="native")
    domain=plan["rank_domain"];budget=plan["ternary_sparse_entries"]*plan["ternary_sparse_id_bytes"]
    previous=0;max_words=0;previous_counts=[]
    for cur in module.REFERENCE[:-1]:
        if previous+cur>plan["ternary_sparse_entries"] and 3*cur<domain-previous-cur:
            assert previous
            least=minimum_previous_chunk_words(domain,previous,budget)
            assert least and previous_chunk_bound(domain,previous,budget,least)
            if least>1:assert previous_chunk_bound(domain,previous,budget,least-1) is None
            max_words=max(max_words,least);previous_counts.append(previous)
        previous=cur
    assert len(previous_counts)==45
    print("highest minimum per chunk words",max_words,"bytes per warp",max_words*4,
          "peak bound",previous_chunk_bound(domain,max(previous_counts),budget,max_words))
