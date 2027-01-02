from itertools import permutations
from math import factorial
from random import Random

import pytest
from multigpubfs import GraphDefinition
from multigpubfs.rolling_graded_permutation import RollingGradedPermutation,radix_geometry,rolling_reference
from test_graded_permutation import sign,swap,reference


def test_independent_directed_layers():
    rng=Random(20270102);accepted=0
    for n in range(4,7):
        vertices=list(permutations(range(n)));index={v:i for i,v in enumerate(vertices)}
        grades=[sign(v) for v in vertices]
        odd=[v for v in vertices if sign(v)]
        for _ in range(30):
            moves=[rng.choice(odd) for _ in range(rng.randrange(1,5))]
            # Active coordinate removal is handled by the compiler.
            graph=GraphDefinition.permutation([list(row) for row in moves],list(range(n)))
            proof=RollingGradedPermutation.compile(graph)
            if proof is None:continue
            d=len(proof.coordinates)
            vs=list(permutations(range(d)));ix={v:i for i,v in enumerate(vs)}
            neighbors=[[ix[tuple(v[i] for i in row)] for row in proof.moves] for v in vs]
            expected=reference(proof.moves,tuple(range(d)))
            got=rolling_reference(neighbors,[sign(v) for v in vs],0,2,proof.radius)
            assert got==[{ix[v] for v in layer} for layer in expected]
            if proof.full_domain:assert sum(map(len,got))==factorial(d)
            accepted+=1
    assert accepted>0


def test_general_grade_and_history_reuse():
    rng=Random(63)
    for period in range(2,7):
        for width in range(1,13):
            for _ in range(5):
                # Each label is a grade-advancing bijection assembled from
                # arbitrary maps between classes. Its order gives a valid
                # global return witness; derive the radius from actual cycles.
                maps=[]
                for _ in range(3):
                    rows=[rng.sample(range(width),width) for _ in range(period)]
                    maps.append(tuple(((g+1)%period)*width+rows[g][i] for g in range(period) for i in range(width)))
                from multigpubfs.rolling_graded_permutation import inverse_order
                k=max(1 if inv in maps else order-1 for inv,order in map(inverse_order,maps))
                nb=[tuple(row[i] for row in maps) for i in range(period*width)]
                seen={0};frontier={0};expected=[frontier]
                while True:
                    frontier={v for u in frontier for v in nb[u]}-seen
                    if not frontier:break
                    seen|=frontier;expected.append(frontier)
                assert rolling_reference(nb,[i//width for i in range(len(nb))],0,period,k)==expected


def test_radix_and_native_word_oracle():
    rng=Random(123)
    for colors in range(2,500):
        slots=radix_geometry(colors)
        assert colors**slots<=2**32<colors**(slots+1)
        digits=[rng.randrange(colors) for _ in range(slots)]
        packed=sum(v*colors**i for i,v in enumerate(digits))
        assert packed<2**32
        assert [packed//colors**i%colors for i in range(slots)]==digits


def test_capacity_general_and_full_claim():
    from multigpubfs._topspin import rolling_graded_permutation_capacity_request
    n=15
    moves=[swap(n,i,i+1) for i in range(n-1)]+[[1,2,3,0]+list(range(4,n))]
    g=GraphDefinition.permutation(moves,list(range(n)))
    proof=RollingGradedPermutation.compile(g)
    assert proof.full_domain and proof.radius==3 and proof.history==2 and proof.slots==20
    cap={"rolling_graded_permutation_pull_v1":True}
    inv=[dict(free_bytes=280<<30)]
    plan=rolling_graded_permutation_capacity_request(g,None,cap,{},[0],inv,reachable=None,deadline=None)
    assert plan["rolling_history"]==2 and plan["graded_plan"]["bits_per_state"]==1.6
    assert plan["rotation_full_domain"] and plan["graded_plan"]["allocation_bytes"][0]>=proof.arena_bytes
    assert rolling_graded_permutation_capacity_request(g,None,{}, {},[0],inv,reachable=None,deadline=None) is None
    assert rolling_graded_permutation_capacity_request(g,None,cap,{"MGBFS_ORBIT_BITS":"2"},[0],inv,reachable=None,deadline=None) is None
    assert rolling_graded_permutation_capacity_request(g,None,cap,{},[0],[dict(free_bytes=100<<30)],reachable=None,deadline=None) is None
    g=GraphDefinition.permutation([[1,2,3,0]],[0,1,2,3])
    assert not RollingGradedPermutation.compile(g).full_domain
    inv=[dict(free_bytes=1<<30)]
    assert rolling_graded_permutation_capacity_request(g,None,cap,{},[0],inv,reachable=None,deadline=None) is None
    partial=rolling_graded_permutation_capacity_request(g,None,cap,{},[0],inv,reachable=None,deadline=None,witnessed_capacity_stop=True)
    assert not partial["rotation_full_domain"] and partial["orbit_reachable_states"] is None


def test_native_refuses_wrong_history_before_devices():
    import ctypes as ct,os
    from pathlib import Path
    path=Path(os.environ.get("MGBFS_CUDA_LIB_DIR",""))/"libmgbfs_cuda.so"
    if not path.is_file():pytest.skip("native build not available")
    from multigpubfs import _topspin
    from multigpubfs.graded_permutation_native import native_call
    library=ct.CDLL(str(path))
    if not hasattr(library,"mgbfs_rolling_graded_permutation_pull_v1"):pytest.skip("rolling ABI not built")
    assert library.mgbfs_rolling_graded_permutation_pull_v1()==1
    request=dict(library=str(path),graded_permutation=True,rolling_graded=True,rolling_history=3,
                 n=4,rotation_moves=[[1,2,3,0],[1,0,2,3]],devices=[0],owner_word_ends=[1],max_seconds=None)
    with pytest.raises(RuntimeError,match="rolling history receipt mismatch"):
        _topspin._native_call(request)
    request.update(rolling_history=2,rotation_moves=[[1,2,0,3]])
    with pytest.raises(RuntimeError,match="does not flip parity"):
        _topspin._native_call(request)


def test_worker_receipt_distinguishes_rolling_history(monkeypatch,tmp_path):
    from multigpubfs import _topspin
    g=GraphDefinition.permutation([[1,2,3,0],[1,0,2,3]],[17,-3,10,99])
    proof=RollingGradedPermutation.compile(g)
    plan=proof.estimate([dict(free_bytes=1<<30)],[[True]],terminal_capacity=4096,context_guard=64<<20)
    req=dict(graded_permutation=True,rolling_graded=True,rolling_history=proof.history,
             rolling_slots=proof.slots,n=4,mode="dense",rank_layout="graded_lex",
             rank_domain=24,allocated_rank_domain=24,rotation_moves=proof.moves,rotation_shifts=0,
             rotation_full_domain=True,orbit_reachable_states=24,orbit_kind="rolling_graded_permutation",
             coordinates=proof.coordinates,ring_capacity=0,max_seconds=None,
             owner_word_ends=plan["owner_word_ends"],graded_plan=plan)
    allocation=list(plan["allocation_bytes"]);layers=list(map(len,reference(proof.moves,tuple(range(4)))))
    result=dict(graded_permutation=True,rolling_history=2,allocated_bytes=allocation,sampled_used_bytes=allocation,
                frontier_peak_bytes=8,layers=layers,states=24,status=0,wall_ns=100,
                previous_ids=None,terminal_ids=None,sent_bytes=0,sent_messages=0,peer_bytes=None)
    monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *a:({"cuda_library_sha256":"mock"},"mock"))
    monkeypatch.setattr(_topspin,"_invoke",lambda *a,**k:result)
    report=_topspin.traverse(g,tmp_path/"result","mock",{},[0],req)
    assert report["orbit_storage_bits_per_state"]==1.6 and report["rolling_history"]==2
    assert report["orbit_full_domain_allocation"]["owner_units"]=="rolling_radix_plane_words"
    result["rolling_history"]=3
    with pytest.raises(RuntimeError,match="ALLOCATION_RECEIPT"):
        _topspin.traverse(g,tmp_path/"invalid","mock",{},[0],req)
