from itertools import permutations
from pathlib import Path
import importlib.util
from math import factorial
from random import Random

def reference(neighbors,root):
    current={root};seen=set(current);layers=[current]
    while True:
        current={v for u in current for v in neighbors[u]}-seen
        if not current:return layers
        seen|=current;layers.append(current)

def trit_pull(neighbors,root,rng):
    n=len(neighbors);width=20;powers=[3**i for i in range(width)]
    words=[0]*((n+width-1)//width)
    words[root//width]=powers[root%width]
    current=1;layers=[{root}]
    def trit(v):return words[v//width]//powers[v%width]%3
    while True:
        previous=3-current;next_set=set()
        order=list(range(len(words)));rng.shuffle(order)
        for word in order:
            old=words[word];new=0
            for lane in range(width):
                vertex=word*width+lane
                if vertex>=n:break
                value=old//powers[lane]%3
                if value==current:new+=current*powers[lane]
                elif not value and any(trit(v)==current for v in neighbors[vertex]):
                    new+=previous*powers[lane];next_set.add(vertex)
            words[word]=new
        # No read of current membership can change within this layer.
        assert {v for v in range(n) if trit(v)==current}==layers[-1]
        if not next_set:return layers
        assert {v for v in range(n) if trit(v)==previous}==next_set
        layers.append(next_set);current=previous

def test_ternary_word_update_arbitrary_order():
    rng=Random(3945)
    for n in range(1,101):
        for _ in range(4):
            edges=[set() for _ in range(n)]
            for i in range(n):
                for j in range(i,n):
                    if rng.randrange(1+n)==0:
                        edges[i].add(j);edges[j].add(i)
            root=rng.randrange(n)
            assert trit_pull(edges,root,rng)==reference(edges,root)

def test_actual_m2_distinct_and_repeated_nonbipartite():
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rng=Random(458)
    for n,k in ((7,1),(7,2),(8,2)):
        graph=module.graph(n,k);vertices=sorted(set(permutations(graph.start)))
        index={v:i for i,v in enumerate(vertices)}
        edges=[{index[tuple(v[i] for i in row)] for row in graph.action["generators"]} for v in vertices]
        assert all(u in edges[v] for u,adj in enumerate(edges) for v in adj)
        root=index[tuple(graph.start)]
        assert trit_pull(edges,root,rng)==reference(edges,root)
        assert sum(map(len,reference(edges,root)))==factorial(n)//factorial(k)

def test_native_geometry_reaches_actual_m2_and_requires_atomic_link():
    from multigpubfs.ternary_permutation import TernaryPermutation
    from multigpubfs import GraphDefinition
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for n,k in ((14,1),(15,1),(15,4)):
        proof=TernaryPermutation.compile(module.graph(n,k))
        assert proof is not None and proof.full_domain
        assert proof.domain==factorial(n)//factorial(k)
        assert 4*proof.words==4*((proof.domain+19)//20)
    proof=TernaryPermutation.compile(module.graph(15,4))
    inv=[dict(free_bytes=12<<30)]
    plan=proof.estimate(inv,[[True]],terminal_capacity=4096,context_guard=64<<20)
    assert plan and plan["guarded_bytes"][0]<12<<30<proof.domain//4
    inv=[dict(free_bytes=6<<30)]*2
    assert proof.estimate(inv,[[True,True],[None,True]],terminal_capacity=4096,context_guard=64<<20) is None
    assert proof.estimate(inv,[[True,True],[True,True]],terminal_capacity=4096,context_guard=64<<20)
    assert TernaryPermutation.compile(GraphDefinition.permutation([[1,2,0]],[0,1,2])) is None

def test_ternary_capacity_offer_requires_actual_atomic_peer_evidence(monkeypatch):
    from multigpubfs import _topspin
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    graph=module.graph(15,4)
    calls=[]
    monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *a:({},"library"))
    def probe(request,env,deadline):
        calls.append(request)
        return dict(atomic_peer_access=[[True,True],[True,True]])
    monkeypatch.setattr(_topspin,"_invoke",probe)
    def offer(inventory,devices=(3,5),cap=True,env=None):
        return _topspin.ternary_permutation_capacity_request(graph,None,
            {"ternary_permutation_pull_v1":cap},env or {},devices,inventory,
            reachable=None,deadline=None,native="native")
    inv=[dict(free_bytes=6<<30)]*2
    assert offer(inv,cap=False) is None and not calls
    assert offer(inv,env={"MGBFS_ORBIT_BITS":"2"}) is None and not calls
    assert offer([dict(free_bytes=7<<30)]*2) is None and not calls
    assert offer([dict(free_bytes=4<<30)]*2) is None and not calls
    plan=offer(inv)
    assert plan and plan["rank_domain"]==factorial(15)//factorial(4)
    assert plan["graded_plan"]["bits_per_state"]==1.6
    assert calls and calls[0]["probe_ternary_peers"] and calls[0]["devices"]==(3,5)
    calls.clear()
    assert offer([dict(free_bytes=12<<30)],devices=(7,)) and not calls
    monkeypatch.setattr(_topspin,"_invoke",lambda *a:dict(atomic_peer_access=[[True,True],[False,True]]))
    assert offer(inv) is None

def test_ternary_worker_restores_arbitrary_multiset_lex_ranks(monkeypatch,tmp_path):
    from multigpubfs import GraphDefinition,_topspin
    from multigpubfs.ternary_permutation import TernaryPermutation
    import json,pytest
    g=GraphDefinition.permutation([[1,0,2],[0,2,1]],[17,-3,17])
    proof=TernaryPermutation.compile(g)
    plan=proof.estimate([dict(free_bytes=1<<30)],[[True]],terminal_capacity=4096,context_guard=64<<20)
    req=dict(ternary_permutation=True,n=3,mode="dense",rank_layout="ternary_lex",
             rank_domain=3,allocated_rank_domain=3,rotation_moves=proof.moves,rotation_shifts=0,
             rotation_full_domain=True,orbit_reachable_states=3,orbit_kind="ternary_permutation",
             coordinates=proof.coordinates,start_tokens=proof.start_tokens,token_labels=proof.labels,
             ring_capacity=0,max_seconds=None,owner_word_ends=plan["owner_word_ends"],graded_plan=plan)
    alloc=list(plan["allocation_bytes"])
    result=dict(ternary_permutation=True,allocated_bytes=alloc,sampled_used_bytes=alloc,
                frontier_peak_bytes=4,layers=[1,2],states=3,status=0,wall_ns=100,
                previous_ids=[1],terminal_ids=[0,2],sent_bytes=0,sent_messages=0,peer_bytes=None)
    monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *a:({"cuda_library_sha256":"mock"},"mock"))
    monkeypatch.setattr(_topspin,"_invoke",lambda *a,**k:result)
    report=_topspin.traverse(g,tmp_path/"result","mock",{},[0],req)
    assert report["orbit_storage_bits_per_state"]==1.6
    assert report["orbit_storage_slots_per_word"]==20
    assert report["orbit_storage_layout"]=="base3_word_packed"
    assert report["orbit_full_domain_allocation"]["owner_units"]=="ternary_words"
    state=json.loads((tmp_path/"result"/"states.json").read_bytes())
    assert state["current"]==[[-3,17,17],[17,17,-3]]
    assert state["previous_small"]==[[17,-3,17]]
    with pytest.raises(RuntimeError,match="GRADED_PERMUTATION_ARENA_RECEIPT"):
        _topspin._observed_allocation(req,dict(result,frontier_peak_bytes=8),1)

def test_optional_sparse_receipt_accounts_every_byte_and_preserves_base():
    from multigpubfs import GraphDefinition,_topspin
    from multigpubfs.ternary_permutation import TernaryPermutation
    import pytest
    g=GraphDefinition.permutation([[1,0,2],[0,2,1]],[17,-3,17])
    proof=TernaryPermutation.compile(g)
    plan=proof.estimate([dict(free_bytes=1<<30)],[[True]],terminal_capacity=4096,context_guard=64<<20)
    req=dict(ternary_permutation=True,graded_plan=plan,owner_word_ends=plan["owner_word_ends"],
             rank_domain=3,ternary_sparse_entries=3,ternary_sparse_rank=0,ternary_sparse_id_bytes=4)
    base=plan["allocation_bytes"][0]
    result=dict(ternary_permutation=True,frontier_peak_bytes=32,layers=[1,2],
                allocated_bytes=[base+28],ternary_sparse=dict(requested_entries=3,actual_entries=3,
                                                               statistics=[1,0,0,0,2,0]))
    receipt=_topspin._observed_allocation(req,result,1)
    assert receipt["scratch_bytes_by_rank"]==[28]
    assert receipt["allocated_bytes_by_rank"]==[base+28]
    with pytest.raises(RuntimeError,match="GRADED_PERMUTATION_ALLOCATION_RECEIPT"):
        _topspin._observed_allocation(req,dict(result,allocated_bytes=[base+27]),1)
    pure=dict(result,frontier_peak_bytes=4,allocated_bytes=[base],ternary_sparse=dict(requested_entries=3,actual_entries=0,
                                                              statistics=[0,1,0,0,0,2]))
    assert _topspin._observed_allocation(req,pure,1)["scratch_bytes_by_rank"]==[0]
    no_abi=dict(pure,ternary_sparse=dict(requested_entries=3,actual_entries=0,statistics=None))
    assert _topspin._observed_allocation(req,no_abi,1)["scratch_bytes_by_rank"]==[0]

def test_owned_sparse_lease_per_rank_uses_negotiated_metadata(monkeypatch):
    from multigpubfs import _topspin
    from multigpubfs.ternary_permutation import TernaryPermutation
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    graph=module.graph(15,4)
    monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *a:({},"library"))
    monkeypatch.setattr(_topspin,"_invoke",lambda *a:dict(atomic_peer_access=[[True,True],[True,True]]))
    capabilities={"ternary_permutation_pull_v1":True,"ternary_permutation_hybrid_v1":True,
                  "ternary_permutation_owned_hybrid_metadata_bytes":56}
    inv=[dict(free_bytes=6<<30,additional_reserve_bytes=100<<20),
         dict(free_bytes=6<<30,additional_reserve_bytes=200<<20)]
    request=_topspin.ternary_permutation_capacity_request(graph,None,capabilities,{},[0,1],inv,
            reachable=None,deadline=None,native="native")
    assert request and "ternary_sparse_entries_by_rank" in request
    entries=request["ternary_sparse_entries_by_rank"];base=request["graded_plan"]["guarded_bytes"]
    for i,n in enumerate(entries):
        assert n>0
        assert base[i]+n*8+16+56*2+inv[i]["additional_reserve_bytes"]<=inv[i]["free_bytes"]
        assert base[i]+(n+1)*8+16+56*2+inv[i]["additional_reserve_bytes"]>inv[i]["free_bytes"]
    assert request["ternary_sparse_headroom_by_rank"]==[164<<20,264<<20]
    capabilities.pop("ternary_permutation_owned_hybrid_metadata_bytes")
    old=_topspin.ternary_permutation_capacity_request(graph,None,capabilities,{},[0,1],inv,
            reachable=None,deadline=None,native="native")
    assert old and "ternary_sparse_entries_by_rank" not in old

def test_owned_sparse_receipt_charges_real_metadata_on_each_admitted_rank():
    from multigpubfs import GraphDefinition,_topspin
    from multigpubfs.ternary_permutation import TernaryPermutation
    import pytest
    g=GraphDefinition.permutation([[1,0,2,3,4],[0,2,1,3,4],[0,1,3,2,4],[0,1,2,4,3]],list(range(5)))
    proof=TernaryPermutation.compile(g)
    plan=proof.estimate([dict(free_bytes=1<<30)]*2,[[True,True],[True,True]],terminal_capacity=4096,context_guard=64<<20)
    req=dict(ternary_permutation=True,graded_plan=plan,owner_word_ends=plan["owner_word_ends"],
             rank_domain=proof.domain,ternary_sparse_entries_by_rank=[4,5],
             ternary_sparse_id_bytes=4,ternary_sparse_metadata_bytes=56)
    base=list(plan["allocation_bytes"]);scratch=3*4+16+56*2
    result=dict(ternary_permutation=True,frontier_peak_bytes=4*proof.words+scratch,layers=[1,2],
                allocated_bytes=[base[0]+scratch,base[1]],
                ternary_sparse=dict(requested_entries_by_rank=[4,5],actual_entries_by_rank=[3,0],
                                    statistics=[1,0,0,1,4,0]))
    receipt=_topspin._observed_allocation(req,result,2)
    assert receipt["scratch_bytes_by_rank"]==[scratch,0]
    with pytest.raises(RuntimeError,match="GRADED_PERMUTATION_ALLOCATION_RECEIPT"):
        _topspin._observed_allocation(req,dict(result,allocated_bytes=[base[0]+scratch-1,base[1]]),2)
    invalid=dict(result,ternary_sparse=dict(requested_entries_by_rank=[4,5],
                    actual_entries_by_rank=[5,0],statistics=[1,0,0,1,4,0]))
    with pytest.raises(RuntimeError,match="TERNARY_OWNED_SPARSE_RECEIPT"):
        _topspin._observed_allocation(req,invalid,2)

def test_mixed_receipt_overlap_and_actual_dynamic_dispatch():
    import ctypes as ct
    from types import SimpleNamespace
    import pytest
    from multigpubfs import GraphDefinition,_topspin
    from multigpubfs.graded_permutation_native import native_call
    from multigpubfs.ternary_permutation import TernaryPermutation
    g=GraphDefinition.permutation([[1,0,2,3,4],[0,2,1,3,4],[0,1,3,2,4],[0,1,2,4,3]],list(range(5)))
    proof=TernaryPermutation.compile(g)
    plan=proof.estimate([dict(free_bytes=1<<30)]*2,[[True,True],[True,True]],terminal_capacity=4096,context_guard=64<<20)
    req=dict(ternary_permutation=True,graded_plan=plan,owner_word_ends=plan["owner_word_ends"],
             rank_domain=proof.domain,ternary_sparse_entries_by_rank=[4,5],
             ternary_sparse_id_bytes=4,ternary_sparse_metadata_bytes=56,
             ternary_sparse_headroom_by_rank=[0,0],devices=[0,1],n=5,
             start_tokens=list(range(5)),rotation_moves=g.action["generators"])
    base=list(plan["allocation_bytes"]);scratch=3*4+16+56*2
    sparse=dict(requested_entries_by_rank=[4,5],actual_entries_by_rank=[3,0],
                statistics=[1,1,0,1,4,25],mixed_layers=1)
    result=dict(ternary_permutation=True,frontier_peak_bytes=4*proof.words+scratch,layers=[1,2],
                allocated_bytes=[base[0]+scratch,base[1]],ternary_sparse=sparse)
    assert _topspin._observed_allocation(req,result,2)["scratch_bytes_by_rank"]==[scratch,0]
    for wrong in (0,2,-1,True):
        with pytest.raises(RuntimeError,match="TERNARY_SPARSE_LAYER_RECEIPT"):
            _topspin._observed_allocation(req,dict(result,ternary_sparse=dict(sparse,mixed_layers=wrong)),2)
    def old(*a):
        assert len(a[-1])==6
        a[-2][0]=3;a[-1][0]=1
        return 0
    def mixed(*a):
        assert len(a[-4])==7 and a[-3]==0
        a[-5][0]=3
        for i,v in enumerate([1,1,0,1,4,25,1]):a[-4][i]=v
        ct.cast(a[-2],ct.POINTER(ct.c_uint32))[0]=2
        return 0
    library=SimpleNamespace(mgbfs_ternary_permutation_pull_v1=lambda:1,
        mgbfs_ternary_permutation_traverse_v1=old,
        mgbfs_ternary_permutation_owned_hybrid_v1=lambda:56,
        mgbfs_ternary_permutation_traverse_owned_hybrid_v1=old,
        mgbfs_ternary_permutation_mixed_v1=lambda:7,
        mgbfs_ternary_permutation_traverse_mixed_v1=mixed)
    out=native_call(req,library,_topspin._Result,_topspin._Cancel,8,8)
    assert out["ternary_sparse"]==sparse and out["ternary_peer_mode"]==2
    def snapshot(*a):
        assert len(a[-4])==8
        a[-5][0]=3
        for i,v in enumerate([1,1,0,1,4,25,1,1]):a[-4][i]=v
        ct.cast(a[-2],ct.POINTER(ct.c_uint32))[0]=2
        return 0
    library.mgbfs_ternary_permutation_snapshot_v1=lambda:8
    library.mgbfs_ternary_permutation_traverse_snapshot_v1=snapshot
    out=native_call(req,library,_topspin._Result,_topspin._Cancel,8,8)
    assert out["ternary_sparse"]==dict(sparse,snapshot_layers=1)
    assert _topspin._observed_allocation(req,dict(result,ternary_sparse=out["ternary_sparse"]),2)["scratch_bytes_by_rank"]==[scratch,0]
    for wrong in (2,-1,True):
        with pytest.raises(RuntimeError,match="TERNARY_SNAPSHOT_RECEIPT"):
            _topspin._observed_allocation(req,dict(result,ternary_sparse=dict(sparse,snapshot_layers=wrong)),2)
    def chunk(*a):
        assert len(a[-4])==9
        a[-5][0]=3
        for i,v in enumerate([1,1,0,1,4,25,1,1,1]):a[-4][i]=v
        ct.cast(a[-2],ct.POINTER(ct.c_uint32))[0]=2
        return 0
    library.mgbfs_ternary_permutation_chunk_snapshot_v1=lambda:9
    library.mgbfs_ternary_permutation_traverse_chunk_snapshot_v1=chunk
    out=native_call(req,library,_topspin._Result,_topspin._Cancel,8,8)
    assert out["ternary_sparse"]==dict(sparse,snapshot_layers=1,chunk_snapshot_layers=1)
    assert _topspin._observed_allocation(req,dict(result,ternary_sparse=out["ternary_sparse"]),2)["scratch_bytes_by_rank"]==[scratch,0]
    for wrong in (2,-1,True):
        with pytest.raises(RuntimeError,match="TERNARY_CHUNK_SNAPSHOT_RECEIPT"):
            _topspin._observed_allocation(req,dict(result,ternary_sparse=dict(sparse,snapshot_layers=1,chunk_snapshot_layers=wrong)),2)
    library.mgbfs_ternary_permutation_chunk_snapshot_v1=lambda:0
    library.mgbfs_ternary_permutation_snapshot_v1=lambda:0
    library.mgbfs_ternary_permutation_mixed_v1=lambda:6
    out=native_call(req,library,_topspin._Result,_topspin._Cancel,8,8)
    assert "mixed_layers" not in out["ternary_sparse"]
    assert out["ternary_sparse"]["statistics"]==[1,0,0,0,0,0]

def test_serial_peer_capacity_without_native_atomic_links(monkeypatch):
    from multigpubfs import _topspin
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    graph=module.graph(15,4)
    monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *a:({},"library"))
    evidence=dict(atomic_peer_access=[[True,False],[False,True]],
                  direct_peer_access=[[True,True],[True,True]])
    calls=[]
    def probe(req,*a):
        calls.append(req)
        return evidence
    monkeypatch.setattr(_topspin,"_invoke",probe)
    caps={"ternary_permutation_pull_v1":True,"ternary_permutation_peer_modes_v1":True,
          "ternary_permutation_hybrid_v1":True,"ternary_permutation_owned_hybrid_metadata_bytes":56}
    inv=[dict(free_bytes=6<<30)]*2
    def offer():return _topspin.ternary_permutation_capacity_request(graph,None,caps,{},[0,1],inv,
            reachable=None,deadline=None,native="native")
    plan=offer()
    assert plan["ternary_serial_peer"] is True and calls[-1]["probe_ternary_modes"]
    assert "ternary_sparse_entries_by_rank" not in plan
    base=list(plan["graded_plan"]["allocation_bytes"])
    result=dict(ternary_permutation=True,allocated_bytes=base,frontier_peak_bytes=4*((plan["rank_domain"]+19)//20),
                ternary_peer_mode=3)
    assert _topspin._observed_allocation(plan,result,2)["bits"]==1.6
    import pytest
    with pytest.raises(RuntimeError,match="TERNARY_PEER_MODE_RECEIPT"):
        _topspin._observed_allocation(plan,dict(result,ternary_peer_mode=0),2)
    evidence["direct_peer_access"]=[[True,True],[False,True]]
    assert offer() is None
    evidence["direct_peer_access"]=[[True,True],[True,True]]
    evidence["atomic_peer_access"]=[[True,True],[True,True]]
    plan=offer()
    assert plan["ternary_serial_peer"] is False and "ternary_sparse_entries_by_rank" in plan

def test_ternary_dihedral_offer_is_structural_and_charges_descriptor():
    from multigpubfs import _topspin
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    caps={"ternary_permutation_pull_v1":True,"ternary_permutation_dihedral_move_bytes":3}
    for n,k,gib in ((14,1,18),(15,4,12)):
        g=module.graph(n,k);inv=[dict(free_bytes=gib<<30)]
        def offer(cap,inventory=inv):
            return _topspin.ternary_permutation_capacity_request(g,None,cap,{},[0],inventory,
                    reachable=None,deadline=None,native="native")
        plain=offer({"ternary_permutation_pull_v1":True})
        orbit=offer(caps)
        assert orbit["ternary_dihedral"] and orbit["rank_layout"]=="ternary_dihedral"
        assert orbit["ternary_dihedral_local_generators"]==2
        assert orbit["rank_domain"]==plain["rank_domain"]
        assert orbit["graded_plan"]["allocation_bytes"][0]==plain["graded_plan"]["allocation_bytes"][0]+9
        exact_floor=[dict(free_bytes=plain["graded_plan"]["guarded_bytes"][0])]
        fallback=offer(caps,exact_floor)
        assert fallback and fallback["rank_layout"]=="ternary_lex"

def test_ternary_dihedral_terminal_ids_restore_original_coordinates(monkeypatch,tmp_path):
    from multigpubfs import _topspin
    from multigpubfs.orbit_actions import discover_dihedral_orbit,decode_dihedral_multiset_id
    from multigpubfs.ternary_permutation import TernaryPermutation
    import json,pytest
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for k in (1,2):
        g=module.graph(7,k);o=discover_dihedral_orbit(g);assert o and o.full_domain
        proof=TernaryPermutation.compile(g)
        plan=proof.estimate([dict(free_bytes=1<<30)],[[True]],terminal_capacity=4096,context_guard=64<<20)
        extra=len(o.moves)*3
        plan=dict(plan,allocation_bytes=[plan["allocation_bytes"][0]+extra],
                  guarded_bytes=[plan["guarded_bytes"][0]+extra])
        tokens=o.start_tokens or tuple(range(7))
        labels=o.labels or tuple(g.start[i] for i in o.coordinates)
        ids={}
        for identifier in range(o.rank_domain):
            coordinate_state=decode_dihedral_multiset_id(identifier,labels,tokens)
            state=list(g.start)
            for p,v in zip(o.coordinates,coordinate_state):state[p]=v
            ids[tuple(state)]=identifier
        assert len(ids)==o.rank_domain
        layers=g.exact_layers(o.rank_domain)
        req=dict(ternary_permutation=True,ternary_dihedral=True,ternary_dihedral_move_bytes=3,
                 ternary_dihedral_local_generators=o.local_generators,n=7,mode="dense",
                 rank_layout="ternary_dihedral",rank_domain=o.rank_domain,allocated_rank_domain=o.rank_domain,
                 rotation_moves=o.moves,rotation_shifts=0,rotation_full_domain=True,
                 orbit_reachable_states=o.rank_domain,orbit_kind="ternary_permutation",
                 coordinates=o.coordinates,start_tokens=tokens,token_labels=labels,
                 ring_capacity=0,max_seconds=None,owner_word_ends=plan["owner_word_ends"],graded_plan=plan)
        result=dict(ternary_permutation=True,ternary_dihedral=True,ternary_peer_mode=1,
                    ternary_dihedral_local_generators=o.local_generators,
                    allocated_bytes=plan["allocation_bytes"],sampled_used_bytes=plan["allocation_bytes"],
                    frontier_peak_bytes=4*proof.words,layers=list(map(len,layers)),states=o.rank_domain,status=0,
                    wall_ns=100,previous_ids=[ids[tuple(s)] for s in layers[-2]],
                    terminal_ids=[ids[tuple(s)] for s in layers[-1]],sent_bytes=0,sent_messages=0,peer_bytes=None)
        monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *a:({"cuda_library_sha256":"mock"},"mock"))
        monkeypatch.setattr(_topspin,"_invoke",lambda *a,**k:result)
        report=_topspin.traverse(g,tmp_path/f"result{k}","mock",{},[0],req)
        assert report["ternary_dihedral_local_generators"]==2
        assert report["ternary_peer_mode"]=="SINGLE_OWNER"
        out=json.loads((tmp_path/f"result{k}"/"states.json").read_bytes())
        assert out["current"]==sorted(map(list,layers[-1]))
        assert out["previous_small"]==sorted(map(list,layers[-2]))
        with pytest.raises(RuntimeError,match="TERNARY_DIHEDRAL_RECEIPT"):
            _topspin._observed_allocation(req,dict(result,ternary_dihedral=False),1)
