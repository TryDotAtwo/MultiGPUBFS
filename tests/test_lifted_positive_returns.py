from time import monotonic
from random import Random
from itertools import product
from collections import deque
import pytest
from multigpubfs import GraphDefinition,_topspin
from multigpubfs.lifted_tuple_grade import compile_permutation_grade,compile_lifted_tuple_grade,compile_graded_digit_machine,machine_witnesses
from multigpubfs.graded_digit_return import verify_machine_returns
from multigpubfs.structural_storage import ProofStorage


def graph_from_pairs(blocks):
    n=9*blocks;root=[0]*n;rows=[]
    for b in range(blocks):
        x=9*b;y=x+3;root[x]=root[y]=1
        for dy in (1,2,3):
            row=list(range(n))
            row[x:x+3]=[x+(i+1)%3 for i in range(3)]
            row[y:y+6]=[y+(i+dy)%6 for i in range(6)]
            rows.append(row)
    return GraphDefinition.permutation(rows,root)


def test_actual_projected_tuple_relations_are_exact_on_every_small_orbit():
    rng=Random(78631);checked=0
    for _ in range(480):
        sizes=tuple(rng.randrange(2,7) for _ in range(rng.randrange(1,4)))
        moves=[tuple(tuple(rng.sample(range(s),s)) for s in sizes) for _ in range(rng.randrange(1,4))]
        storage=ProofStorage(lambda:None)
        g=compile_lifted_tuple_grade(sizes,moves,storage,lease=10**7)
        if not g or g.history<=1:continue
        root=(0,)*len(sizes);orbit={root};todo=[root]
        for u in todo:
            for a in moves:
                v=tuple(row[x] for row,x in zip(a,u))
                if v not in orbit:orbit.add(v);todo.append(v)
        vs=tuple(orbit);index={v:i for i,v in enumerate(vs)}
        maps=[tuple(index[tuple(row[x] for row,x in zip(moves[j],v))] for v in vs) for j in g.labels]
        goals=[]
        for a in maps:
            b=[0]*len(a)
            for i,j in enumerate(a):b[j]=i
            goals.append(tuple(b))
        limit=g.history-1
        # Limit this oracle to a small bounded word count, not production.
        limit=min(limit,2);cap=limit*g.period-1
        ident=tuple(range(len(vs)));seen={ident:0};queue=deque([ident])
        while queue:
            a=queue.popleft()
            if seen[a]==cap:continue
            for b in maps:
                w=tuple(b[i] for i in a)
                if w not in seen:seen[w]=seen[a]+1;queue.append(w)
        s=g.shorten_to_capacity(limit,lambda:None)
        assert bool(s)==all(t in seen for t in goals)
        if s:
            m=compile_graded_digit_machine(s,storage,lease=10**7)
            assert m and verify_machine_returns(m,storage,lease=10**7)
            for j,word in enumerate(s.positive_words):
                a=ident
                for k in word:a=tuple(maps[k][i] for i in a)
                assert a==goals[j]
        checked+=1
    print("eligible independent tuple-map controls",checked)
    assert checked>10


def test_repeated_token_capacity_rescue_and_native_word_proof():
    graph=graph_from_pairs(8);storage=ProofStorage(lambda:None)
    small=graph_from_pairs(1)
    assert sum(map(len,small.exact_layers(18)))==18
    chart=compile_permutation_grade(small,storage,lease=10**7);g=chart.grade
    assert g.history==2 and g.period==3 and g.domain==18
    shorter=g.shorten_to_capacity(1,lambda:None);assert shorter and shorter.history==1
    inv=[dict(free_bytes=1536<<20)]
    caps=dict(lifted_tuple_grade_pull_v1=True)
    assert _topspin.lifted_tuple_grade_capacity_request(graph,None,caps,{},[0],inv,deadline=monotonic()+10) is None
    caps.update(lifted_tuple_grade_word_v1=True,lifted_tuple_grade_word_push_metadata_bytes=32)
    req=_topspin.lifted_tuple_grade_capacity_request(graph,None,caps,{},[0],inv,deadline=monotonic()+10)
    assert req and req["rank_domain"]==18**8 and req["rolling_history"]==1 and req["rolling_slots"]==32
    assert req["lifted_word_witnesses"] and req["graded_push_core"] and req["rotation_full_domain"]
    assert req["graded_plan"]["guarded_bytes"][0]<=1536<<20
    finite=_topspin.lifted_tuple_grade_capacity_request(graph,10,caps,{},[0],inv,deadline=monotonic()+10)
    assert finite and finite["lifted_word_witnesses"] and "graded_push_core" not in finite
    import os,ctypes as ct
    from pathlib import Path
    path=Path(os.environ.get("MGBFS_CUDA_LIB_DIR",""))/"libmgbfs_cuda.so"
    if not path.is_file():return
    lib=ct.CDLL(str(path))
    if not hasattr(lib,"mgbfs_lifted_tuple_grade_word_push_v1"):return
    assert lib.mgbfs_lifted_tuple_grade_word_v1()==1
    assert lib.mgbfs_lifted_tuple_grade_word_push_v1()==32
    assert lib.mgbfs_lifted_tuple_grade_word_cost_v1()==30
    req.update(library=str(path),devices=[2**32-1])
    with pytest.raises(RuntimeError,match="cudaGetDevice|invalid graded pull device"):
        _topspin._native_call(req)
    with pytest.raises(RuntimeError,match="cudaGetDevice|invalid graded pull device"):
        _topspin._native_call(dict(finite,library=str(path),devices=[2**32-1]))
    with pytest.raises(RuntimeError,match="positive return witness"):
        _topspin._native_call(dict(req,lifted_witnesses=req["lifted_witnesses"][:-1]))
    bad=list(req["lifted_witnesses"]);bad[1]=req["lifted_labels"]
    with pytest.raises(RuntimeError,match="positive return witness"):
        _topspin._native_call(dict(req,lifted_witnesses=bad))
