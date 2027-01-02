from itertools import product
from math import gcd
from random import Random
from collections import deque

from multigpubfs.lifted_tuple_grade import compile_lifted_tuple_grade
from multigpubfs.structural_storage import ProofStorage
from multigpubfs.rolling_graded_permutation import rolling_reference


def exact(sizes,moves):
    root=(0,)*len(sizes);dist={root:0};queue=deque([root]);steps={}
    while queue:
        u=queue.popleft()
        for j,a in enumerate(moves):
            v=tuple(row[x] for row,x in zip(a,u));steps[u,j]=v
            if v not in dist:dist[v]=dist[u]+1;queue.append(v)
    active=[j for j in range(len(moves)) if any(steps[u,j]!=u for u in dist)]
    period=0
    for u in dist:
        for j in active:period=gcd(period,dist[u]+1-dist[steps[u,j]])
    return dist,active,period,steps


def check(sizes,moves):
    dist,active,period,steps=exact(sizes,moves)
    receipt={}
    # This is a test resource budget, not a production selection rule.
    g=compile_lifted_tuple_grade(sizes,moves,ProofStorage(lambda:None),lease=10**7,receipt=receipt)
    if period<=1:
        assert g is None
        assert receipt["period"]==1 if active else receipt["status"]=="TRIVIAL_ROOT_ORBIT"
        return 0,0
    assert g and g.period==period and g.domain==len(dist) and g.labels==tuple(active)
    assert g.history>=1
    ids={u:i for i,u in enumerate(dist)}
    grades=[dist[u]%period for u in dist]
    neighbors=[[ids[steps[u,j]] for j in active] for u in dist]
    layers=rolling_reference(neighbors,grades,0,period,max(g.return_bounds))
    expect=[{i for u,i in ids.items() if dist[u]==d} for d in range(max(dist.values())+1)]
    assert layers==expect
    witnessed=set()
    for u,d in dist.items():
        digits=g.encode(u)
        assert digits is not None and g.decode(digits)==u
        key=g.grade_rank(digits)
        assert key[0]==d%period and g.unrank(*key)==digits
        assert key not in witnessed;witnessed.add(key)
        for k,j in enumerate(active):
            v=steps[u,j];assert g.apply_inverse(v,k)==u
    assert len(witnessed)==len(dist)
    return 1,len(dist)


def test_generic_lifted_orbit_grade_and_class_rank():
    rng=Random(731294);nontrivial=states=0
    for f in range(1,5):
        for _ in range(60):
            sizes=tuple(rng.randrange(2,7) for _ in range(f))
            moves=[tuple(tuple(rng.sample(range(s),s)) for s in sizes) for _ in range(rng.randrange(1,5))]
            a,b=check(sizes,moves);nontrivial+=a;states+=b
    assert nontrivial>20 and states>100


def test_nonparity_and_actual_identity_restriction():
    # Distinct tuple action whose grade is three; two independent local
    # cycles with unrelated sizes give a correlated physical orbit.
    a=((1,2,0),(1,2,3,4,5,0));moves=[a]
    assert check((3,6),moves)==(1,6)
    # Label is nominally nonidentity but fixes the actual projection.
    inactive=((0,1,2),(0,1,2,3,5,4))
    a=((1,2,0),(1,2,3,0,4,5))
    assert check((3,6),[a,inactive])==(1,12)


def test_budget_refusal_not_no_grade():
    receipt={}
    g=compile_lifted_tuple_grade((3,),[((1,2,0),)],ProofStorage(lambda:None),lease=1,receipt=receipt)
    assert g is None and receipt["status"]=="DEFERRED" and receipt["period"] is None


def test_exact_inverse_transducer_matches_every_small_orbit_transition():
    from multigpubfs.lifted_tuple_grade import compile_graded_digit_machine
    rng=Random(275031);controls=edges=0
    for _ in range(100):
        sizes=tuple(rng.randrange(2,7) for _ in range(rng.randrange(1,5)))
        moves=[tuple(tuple(rng.sample(range(s),s)) for s in sizes) for _ in range(rng.randrange(1,4))]
        dist,active,period,steps=exact(sizes,moves)
        grade=compile_lifted_tuple_grade(sizes,moves,ProofStorage(lambda:None),lease=10**7)
        if grade is None:continue
        m=compile_graded_digit_machine(grade,ProofStorage(lambda:None),lease=10**7)
        assert m is not None and m.native_payload()
        for u in dist:
            du=grade.encode(u);_,ru=grade.grade_rank(du)
            for k,j in enumerate(active):
                v=steps[u,j];dv=grade.encode(v);gv,rv=grade.grade_rank(dv)
                assert m.predecessor(dv,k)==du
                assert m.predecessor_rank(gv,rv,k)==ru
                edges+=1
        controls+=1
    assert controls>10 and edges>100


def test_general_permutation_source_chart_repeated_roots_and_distinct():
    from multigpubfs import GraphDefinition
    from multigpubfs.lifted_tuple_grade import compile_permutation_grade,compile_graded_digit_machine
    rng=Random(21994);certified=0
    for n in range(3,7):
        for _ in range(25):
            rows=[rng.sample(range(n),n) for _ in range(rng.randrange(1,4))]
            root=[rng.randrange(n) for _ in range(n)]
            graph=GraphDefinition.permutation(rows,root)
            d={tuple(root):0};todo=[tuple(root)];steps={}
            for u in todo:
                for j,a in enumerate(rows):
                    v=tuple(u[i] for i in a);steps[u,j]=v
                    if v not in d:d[v]=d[u]+1;todo.append(v)
            active=[j for j in range(len(rows)) if any(steps[u,j]!=u for u in d)]
            period=0
            for u in d:
                for j in active:period=gcd(period,d[u]+1-d[steps[u,j]])
            receipt={}
            chart=compile_permutation_grade(graph,ProofStorage(lambda:None),lease=10**7,receipt=receipt)
            if period<=1:
                assert chart is None
                continue
            assert chart and chart.grade.period==period and chart.grade.domain==len(d)
            machine=compile_graded_digit_machine(chart.grade,ProofStorage(lambda:None),lease=10**7)
            assert machine
            for u in d:
                digits=chart.encode(u);assert chart.decode(digits)==u
                assert chart.grade.grade_rank(digits)[0]==d[u]%period
                for k,j in enumerate(active):assert machine.predecessor(chart.encode(steps[u,j]),k)==digits
            certified+=1
    assert certified>10


def test_large_correlated_permutation_grade_without_global_enumeration():
    from multigpubfs import GraphDefinition
    from multigpubfs.lifted_tuple_grade import compile_permutation_grade,compile_graded_digit_machine
    actions=([1,2,0,3],[3,0,2,1])
    # Independently check the local orbit and grade before using the
    # product identity; each global label acts on exactly one block.
    local={(0,1,2,3):0};todo=list(local)
    for u in todo:
        for a in actions:
            v=tuple(u[i] for i in a)
            if v not in local:local[v]=local[u]+1;todo.append(v)
    assert len(local)==12
    assert all((local[tuple(u[i] for i in a)]-local[u])%3==1 for u in local for a in actions)
    blocks=8;n=4*blocks;rows=[]
    for b in range(blocks):
        for action in actions:
            row=list(range(n));row[4*b:4*b+4]=[4*b+x for x in action];rows.append(row)
    graph=GraphDefinition.permutation(rows,list(range(n)))
    receipt={};chart=compile_permutation_grade(graph,ProofStorage(lambda:None),lease=10**8,receipt=receipt)
    assert chart and chart.grade.period==3 and chart.grade.history==1 and chart.grade.domain==12**blocks
    machine=compile_graded_digit_machine(chart.grade,ProofStorage(lambda:None),lease=10**8)
    assert machine and len(machine.edges)<chart.grade.domain
    rng=Random(613)
    for _ in range(100):
        state=tuple(4*b+x for b in range(blocks) for x in rng.choice(todo))
        digits=chart.encode(state);assert chart.decode(digits)==state
        for label,row in enumerate(rows):
            target=tuple(state[i] for i in row)
            assert machine.predecessor(chart.encode(target),label)==digits


def test_symbolic_machine_return_witnesses_are_exact():
    from multigpubfs.graded_digit_return import verify_machine_returns
    from multigpubfs.lifted_tuple_grade import compile_graded_digit_machine
    rng=Random(37041);controls=0
    for _ in range(80):
        sizes=tuple(rng.randrange(2,7) for _ in range(rng.randrange(1,5)))
        moves=[tuple(tuple(rng.sample(range(s),s)) for s in sizes) for _ in range(rng.randrange(1,4))]
        grade=compile_lifted_tuple_grade(sizes,moves,ProofStorage(lambda:None),lease=10**7)
        if grade is None:continue
        machine=compile_graded_digit_machine(grade,ProofStorage(lambda:None),lease=10**7)
        r={}
        assert verify_machine_returns(machine,ProofStorage(lambda:None),lease=10**7,receipt=r) is True
        assert r["status"]=="CERTIFIED"
        controls+=1
    assert controls>10


def _small_grade_graph():
    from multigpubfs import GraphDefinition
    return GraphDefinition.permutation([[1,2,0,3],[3,0,2,1]],[17,-2,8,13])


def test_lifted_normal_capacity_plan_and_physical_decode():
    from multigpubfs import _topspin
    from time import monotonic
    graph=_small_grade_graph();caps={"lifted_tuple_grade_pull_v1":True};inv=[dict(free_bytes=1<<30)]
    assert _topspin.lifted_tuple_grade_capacity_request(graph,None,caps,{},[0],inv,deadline=None,
                                                       witnessed_capacity_stop=True) is None
    assert _topspin.lifted_tuple_grade_capacity_request(graph,None,caps,{},[0],inv,deadline=monotonic()+10) is None
    r=_topspin.lifted_tuple_grade_capacity_request(graph,None,caps,{},[0],inv,deadline=monotonic()+10,
                                                witnessed_capacity_stop=True)
    assert r and r["rank_domain"]==12 and r["lifted_period"]==3 and r["rolling_history"]==1
    assert r["rotation_full_domain"] and r["orbit_reachable_states"]==12
    exact=set(tuple(v) for layer in graph.exact_layers(12) for v in layer)
    restored=_topspin._decode_ids(list(range(12)),12,graph.start,r["rank_layout"],12,r)
    assert set(map(tuple,restored))==exact
    plan=r["graded_plan"];arena=4*r["lifted_period"]*plan["owner_word_ends"][0]
    receipt=dict(lifted_tuple_grade=True,rolling_history=1,frontier_peak_bytes=arena,
                 allocated_bytes=list(plan["allocation_bytes"]))
    assert _topspin._observed_allocation(r,receipt,1)["bits"]==1
    assert _topspin.lifted_tuple_grade_capacity_request(graph,None,caps,{"MGBFS_ORBIT_BITS":"2"},[0],inv,
                                                       deadline=monotonic()+10,witnessed_capacity_stop=True) is None


def test_initial_capacity_on_large_proved_orbit():
    from multigpubfs import GraphDefinition,_topspin
    from time import monotonic
    blocks=10;n=4*blocks;rows=[]
    for b in range(blocks):
        for action in ([1,2,0,3],[3,0,2,1]):
            row=list(range(n));row[4*b:4*b+4]=[4*b+x for x in action];rows.append(row)
    graph=GraphDefinition.permutation(rows,list(range(n)))
    cap={"lifted_tuple_grade_pull_v1":True};inv=[dict(free_bytes=8<<30)]
    r=_topspin.lifted_tuple_grade_capacity_request(graph,None,cap,{},[0],inv,deadline=monotonic()+20)
    assert r and r["rank_domain"]==12**blocks and r["graded_plan"]["guarded_bytes"][0]<=8<<30
    assert r["graded_plan"]["bits_per_state"]==1 and r["lifted_period"]==3


def test_actual_native_lifted_positive_return_receipt():
    import os,ctypes as ct,pytest
    from pathlib import Path
    from time import monotonic
    from multigpubfs import _topspin
    path=Path(os.environ.get("MGBFS_CUDA_LIB_DIR",""))/"libmgbfs_cuda.so"
    if not path.is_file():pytest.skip("native build absent")
    lib=ct.CDLL(str(path))
    if not hasattr(lib,"mgbfs_lifted_tuple_grade_pull_v1"):pytest.skip("lifted ABI absent")
    assert lib.mgbfs_lifted_tuple_grade_pull_v1()==1
    graph=_small_grade_graph();caps={"lifted_tuple_grade_pull_v1":True};inv=[dict(free_bytes=1<<30)]
    r=_topspin.lifted_tuple_grade_capacity_request(graph,None,caps,{},[0],inv,deadline=monotonic()+10,
                                                witnessed_capacity_stop=True)
    r.update(library=str(path),devices=[2**32-1])
    with pytest.raises(RuntimeError,match="cudaGetDevice|invalid graded pull device"):
        _topspin._native_call(r)
    with pytest.raises(RuntimeError,match="invalid lifted positive return witness"):
        _topspin._native_call(dict(r,lifted_witnesses=(0,1,0,2)))
    with pytest.raises(RuntimeError,match="invalid lifted program geometry"):
        _topspin._native_call(dict(r,lifted_program=r["lifted_program"][:-1]))
    assert _topspin._native_call(dict(r,lifted_return_work=0))["unavailable"]=="lifted return proof deferred"


def test_lifted_report_uses_verified_original_state_samples(monkeypatch,tmp_path):
    from multigpubfs import _topspin
    from time import monotonic
    graph=_small_grade_graph();caps={"lifted_tuple_grade_pull_v1":True};inv=[dict(free_bytes=1<<30)]
    r=_topspin.lifted_tuple_grade_capacity_request(graph,None,caps,{},[0],inv,deadline=monotonic()+10,
                                                witnessed_capacity_stop=True)
    exact=graph.exact_layers(12)
    from multigpubfs.lifted_tuple_grade import decode_lifted_ordinal
    ordinal={tuple(decode_lifted_ordinal(r["lifted_decoder"],i)):i for i in range(12)}
    result=dict(lifted_tuple_grade=True,rolling_history=1,
                frontier_peak_bytes=12,allocated_bytes=list(r["graded_plan"]["allocation_bytes"]),
                sampled_used_bytes=list(r["graded_plan"]["allocation_bytes"]),
                layers=list(map(len,exact)),states=12,status=0,wall_ns=100,
                previous_ids=[ordinal[tuple(x)] for x in exact[-2]],
                terminal_ids=[ordinal[tuple(x)] for x in exact[-1]],sent_bytes=0,sent_messages=0,peer_bytes=None)
    def invoke(request,*args):
        assert "lifted_decoder" not in request
        return result
    monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *a:({"cuda_library_sha256":"mock"},"mock"))
    monkeypatch.setattr(_topspin,"_invoke",invoke)
    report=_topspin.traverse(graph,tmp_path/"out","mock",{},[0],r)
    assert report["backend"]=="lifted_tuple_grade_dense_frontier"
    assert report["lifted_period"]==3 and report["orbit_storage_bits_per_state"]==1
    import json
    states=json.loads((tmp_path/"out"/"states.json").read_text())
    assert set(map(tuple,states["current"]))==set(map(tuple,exact[-1]))
