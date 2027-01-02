from itertools import permutations
from math import factorial
from random import Random
from pathlib import Path
import importlib.util

from multigpubfs import GraphDefinition
from multigpubfs.graded_permutation import GradedPermutation

def swap(n,a,b):
    row=list(range(n));row[a],row[b]=row[b],row[a]
    return row

def sign(row):
    return sum(x>y for i,x in enumerate(row) for y in row[i+1:])%2

def reference(rows,root):
    frontier={root};seen=set(frontier);out=[frontier]
    while True:
        frontier={tuple(x[i] for i in row) for x in frontier for row in rows}-seen
        if not frontier:return out
        out.append(frontier);seen|=frontier

def pull(rows,n):
    permutations_by_grade=[[v for v in permutations(range(n)) if sign(v)==c] for c in (0,1)]
    index={v:i for vs in permutations_by_grade for i,v in enumerate(vs)}
    planes=[1,0];col=0;out=[{tuple(range(n))}]
    while True:
        opposite=1-col
        # Opposite plane is the previous layer. In-place update of each
        # bit reads its old value and the frozen current parity plane.
        for i,v in enumerate(permutations_by_grade[opposite]):
            bit=1<<i
            eligible=not planes[opposite]&bit and any(
                (planes[col]>>index[tuple(v[j] for j in row)])&1 for row in rows)
            if eligible:planes[opposite]|=bit
            else:planes[opposite]&=~bit
        if not planes[opposite]:return out
        out.append({v for i,v in enumerate(permutations_by_grade[opposite]) if planes[opposite]>>i&1})
        col=opposite

def test_discover_from_arbitrary_actions_and_exact_layers():
    rng=Random(837)
    for n in range(2,7):
        for _ in range(7):
            moves=[swap(n,*rng.sample(range(n),2)) for _ in range(rng.randrange(1,n+1))]
            # Arbitrary odd actions, together with actual inverse.
            row=rng.sample(range(n),n)
            if sign(row):
                inv=[row.index(i) for i in range(n)]
                moves.extend((row,inv))
            # Include fixed positions sharing repeated symbols; duplicates
            # outside active coordinates must not obstruct an injective chart.
            moves=[row+[n,n+1] for row in moves]
            graph=GraphDefinition.permutation(moves,list(range(n))+[0,0])
            proof=GradedPermutation.compile(graph)
            assert proof is not None
            degree=len(proof.coordinates)
            assert proof.domain==factorial(degree)
            assert pull(proof.moves,degree)==reference(proof.moves,tuple(range(degree)))

def test_even_or_missing_inverse_or_repeated_active_decline():
    assert GradedPermutation.compile(GraphDefinition.permutation([[1,2,0]], [0,1,2])) is None
    assert GradedPermutation.compile(GraphDefinition.permutation([[1,2,3,0]], [0,1,2,3])) is None
    assert GradedPermutation.compile(GraphDefinition.permutation([[1,0,2]], [0,0,1])) is None

def test_capacity_and_full_peer_matrix():
    n=15
    proof=GradedPermutation.compile(GraphDefinition.permutation([swap(n,i,i+1) for i in range(n-1)],list(range(n))))
    assert proof is not None and proof.domain==factorial(n)
    inv=[dict(free_bytes=80<<30)]*2
    guard=64<<20
    plan=proof.estimate(inv,[[True,True],[True,True]],terminal_capacity=4096,context_guard=guard)
    assert plan
    assert sum(plan["allocation_bytes"])==proof.domain//8+2*(n*(n-1)+8+4096*8)
    assert all(x<=80<<30 for x in plan["guarded_bytes"])
    assert proof.estimate(inv,[[True,True],[False,True]],terminal_capacity=4096,context_guard=guard) is None
    plan=proof.estimate([dict(free_bytes=160<<30), inv[1]],[[True,None],[None,True]],terminal_capacity=4096,context_guard=guard)
    assert plan["owner_word_ends"]==(proof.words,proof.words)
    assert plan["allocation_bytes"][1]==0

def test_actual_rapaport_eligibility():
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for n,k,accepted in ((7,1,True),(8,1,False),(14,1,False),(15,1,True),(15,4,False),(17,1,False)):
        proof=GradedPermutation.compile(module.graph(n,k))
        assert (proof is not None)==accepted
        if proof is not None and n==7:
            assert pull(proof.moves,n)==reference(proof.moves,tuple(range(n)))
            assert len(pull(proof.moves,n))==23

def test_capacity_offer_uses_actual_peer_evidence_and_preserves_other_paths(monkeypatch):
    from multigpubfs import _topspin
    from multigpubfs import gpu_memory
    n=15
    moves=[swap(n,i,i+1) for i in range(n-1)]
    g=GraphDefinition.permutation(moves,list(range(n)))
    inv=[dict(free_bytes=80<<30)]*2
    calls=[]
    def peers(devs,env,deadline):
        calls.append(devs)
        return {(devs[0],devs[1]):1,(devs[1],devs[0]):1}
    monkeypatch.setattr(gpu_memory,"discover_arena_peers",peers)
    def attempt(inventory=inv,cap=True,env=None,devices=(3,7)):
        return _topspin.graded_permutation_capacity_request(g,None,{"graded_permutation_pull_v1":cap},
                env or {},devices,inventory,reachable=None,deadline=None)
    assert attempt(cap=False) is None and not calls
    assert attempt(env={"MGBFS_ORBIT_BITS":"2"}) is None and not calls
    assert attempt(inventory=[dict(free_bytes=160<<30)]*2) is None and not calls
    assert attempt(inventory=[dict(free_bytes=50<<30)]*2) is None and not calls
    plan=attempt()
    assert plan["rank_domain"]==factorial(n) and plan["rotation_full_domain"]
    assert calls==[(3,7)]
    calls.clear()
    single=attempt(inventory=[dict(free_bytes=160<<30),dict(free_bytes=20<<30)])
    assert single["owner_word_ends"][0]==single["owner_word_ends"][1] and not calls
    monkeypatch.setattr(gpu_memory,"discover_arena_peers",lambda *a:{(3,7):1,(7,3):0})
    assert attempt() is None

def test_full_domain_certificate_is_sufficient_not_assumed():
    # A transposition conjugated by an odd cycle creates a connected
    # transposition graph. A disconnected pair action does not prove S4.
    n=4
    cycle=[1,2,3,0]
    g=GraphDefinition.permutation([swap(n,0,1),cycle,[3,0,1,2]],list(range(n)))
    assert GradedPermutation.compile(g).full_domain
    h=GraphDefinition.permutation([swap(n,0,1),swap(n,2,3)],list(range(n)))
    assert not GradedPermutation.compile(h).full_domain

def test_worker_receipt_and_lex_sample_restore(monkeypatch,tmp_path):
    from multigpubfs import _topspin
    import json
    g=GraphDefinition.permutation([[1,0,2],[0,2,1]], [17,-3,10])
    proof=GradedPermutation.compile(g)
    plan=proof.estimate([dict(free_bytes=1<<30)],[[True]],terminal_capacity=4096,context_guard=64<<20)
    req=dict(graded_permutation=True,n=3,mode="dense",rank_layout="graded_lex",
             rank_domain=6,allocated_rank_domain=6,rotation_moves=proof.moves,rotation_shifts=0,
             rotation_full_domain=True,orbit_reachable_states=6,orbit_kind="graded_permutation",
             coordinates=proof.coordinates,ring_capacity=0,max_seconds=None,
             owner_word_ends=plan["owner_word_ends"],graded_plan=plan)
    allocation=list(plan["allocation_bytes"])
    result=dict(graded_permutation=True,allocated_bytes=allocation,sampled_used_bytes=allocation,
                frontier_peak_bytes=8,layers=[1,2,2,1],states=6,status=0,wall_ns=100,
                previous_ids=[3,4],terminal_ids=[5],sent_bytes=0,sent_messages=0,peer_bytes=None)
    monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *a:({"cuda_library_sha256":"mock"},"mock"))
    monkeypatch.setattr(_topspin,"_invoke",lambda *a,**k:result)
    report=_topspin.traverse(g,tmp_path/"result","mock",{},[0],req)
    assert report["orbit_storage_bits_per_state"]==1
    assert report["orbit_full_domain_allocation"]["owner_units"]=="parity_plane_words"
    assert report["peer_load_traffic"]=="UNMEASURED"
    state=json.loads((tmp_path/"result"/"states.json").read_bytes())
    assert state["current"]==[[10,-3,17]]
    assert state["previous_small"]==sorted([[-3,10,17],[10,17,-3]])
    bad=dict(result,allocated_bytes=[allocation[0]+1])
    import pytest
    with pytest.raises(RuntimeError,match="GRADED_PERMUTATION_ALLOCATION_RECEIPT"):
        _topspin._observed_allocation(req,bad,1)

import pytest

@pytest.mark.parametrize("ternary",[False,True])
def test_ordinary_local_selector_keeps_graded_capacity_only(monkeypatch,tmp_path,ternary):
    import json
    import multigpubfs.api as api
    from multigpubfs import _topspin, distributed_launch, memory_admission, profile_selection, open_session
    from multigpubfs.process_control import NativeGraphAdmissionError
    from multigpubfs.memory_admission import TraversalMemory
    g=GraphDefinition.permutation([[1,0,2,3],[1,2,3,0],[3,0,1,2]], list(range(4)))
    generic=TraversalMemory("segmented24","batch","DEFAULT_HASH",{})
    inventory=[dict(device=0,free_bytes=8<<30,physical_free_bytes=8<<30,
                    cold_additional_reserve_bytes=0,additional_reserve_bytes=0)]
    monkeypatch.setattr(api,"native_runtime",lambda *_a,**_k:("native",{}))
    monkeypatch.setattr(api,"_analytic_plan",lambda *_a,**_k:None)
    monkeypatch.setattr(api.BfsSession,"_live_inventory",lambda *_:inventory)
    monkeypatch.setattr(api.BfsSession,"_memory_policy",lambda *_a,**_k:(generic,{"graded_permutation_pull_v1":True}))
    monkeypatch.setattr(memory_admission,"automatic_dense",lambda *_a,**_k:(None,None))
    monkeypatch.setattr(profile_selection,"registry_source",lambda *_:None)
    def native_plan(*a,**k):
        raise NativeGraphAdmissionError("insufficient VRAM","GENERIC_DISTRIBUTED_NO_CAPACITY")
    monkeypatch.setattr(distributed_launch,"_execution_graph_plan",native_plan)
    def launch(actual,output,*,memory_backend,**options):
        assert options.get("_prepare_execution_env")
        return {"backend":memory_backend}
    monkeypatch.setattr(api,"run_graph",launch)
    monkeypatch.setattr(_topspin,"dihedral_request",lambda *_:dict(n=4,orbit_reachable_states=24))
    monkeypatch.setattr(_topspin,"rotation_execution_candidates",lambda *_a,**_k:{})
    def refuse(*a,**k):raise _topspin.FrontierUnavailable("DIHEDRAL_FRONTIER_VRAM")
    monkeypatch.setattr(_topspin,"admit_frontier",refuse)
    calls=[]
    def offer(graph,*a,**k):
        assert graph.digest()==g.digest() and k["reachable"]==24
        calls.append("offer")
        return {"graded_permutation":True}
    if ternary:
        monkeypatch.setattr(_topspin,"graded_permutation_capacity_request",lambda *a,**k:None)
        def ternary_offer(graph,*a,**k):
            offer(graph,*a,**k)
            return {"ternary_permutation":True}
        monkeypatch.setattr(_topspin,"ternary_permutation_capacity_request",ternary_offer)
    else:
        monkeypatch.setattr(_topspin,"graded_permutation_capacity_request",offer)
    def traverse(graph,output,native,env,devices,request):
        assert request["ternary_permutation" if ternary else "graded_permutation"]
        calls.append("traverse")
        layers=graph.exact_layers(24)
        output.mkdir()
        (output/"states.json").write_text(json.dumps({"current":sorted(layers[-1]),"previous_small":sorted(layers[-2])}))
        return dict(backend=("ternary" if ternary else "graded")+"_permutation_dense_frontier",status="COMPLETE",
                    layer_sizes=list(map(len,layers)),graph_digest=graph.digest())
    monkeypatch.setattr(_topspin,"traverse",traverse)
    with open_session(devices=(0,),output_root=tmp_path,tune="auto") as session:
        result=session.bfs(g,max_seconds=None)
    assert result.bfs_completed and calls==["offer","traverse"]
    assert result.report["execution_selection"]["selected"]==("ternary" if ternary else "graded")+"_permutation_dense"
    assert result.report["execution_selection"]["speed_status"]=="UNVERIFIED"
