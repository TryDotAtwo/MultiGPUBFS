from random import Random
from types import SimpleNamespace
from itertools import product
from collections import Counter
from time import perf_counter

from multigpubfs.binary_affine_normal_nearest import _apply
from multigpubfs.binary_affine_normal_window import compile_binary_normal_window,_compile_suffix_oracle
from test_binary_matrix_normal_nearest import _invertible,_graph


def test_random_normal_window_matches_every_labelled_word():
    rng=Random(165)
    for _ in range(80):
        r=rng.randrange(2,5);I=tuple(1<<j for j in range(r));A=_invertible(r,rng,r)
        if A==I:A=tuple(v^(2 if i==0 else 0) for i,v in enumerate(A))
        pure=[rng.randrange(1,1<<r),0,rng.randrange(1<<r)]
        n=rng.randrange(1,3);cols=tuple([I]*len(pure)+[A]*n);b=rng.randrange(1<<r);bias=tuple(pure+[b]*n)
        chart=SimpleNamespace(bits=r,columns=cols,biases=bias,encode=lambda x:[(x>>j)&1 for j in range(r)]+[1])
        def step(x,label):return _apply(cols[label],x)^bias[label]
        x=0
        for _ in range(2):x=step(x,rng.randrange(len(cols)))
        goals=list(dict.fromkeys([x,rng.randrange(1<<r)]))
        targets=list(enumerate(goals))
        plan=compile_binary_normal_window(chart,targets,2,lambda:None)
        assert plan is not None and plan.proof.result is not None
        distance=plan.proof.result[0]
        expected=[]
        for length in range(distance+3):
            exact=set()
            for word in product(range(len(cols)),repeat=length):
                y=0
                for g in word:y=step(y,g)
                if y in goals:exact.add((word,goals.index(y)))
            expected.append(len(exact))
            got=list(plan.candidates(length,lambda:None))
            assert set(got)==exact and len(got)==len(exact)
        assert all(not n for n in expected[:distance]) and expected[distance]
        if plan.exact_count is not None:assert plan.exact_count==sum(expected)


def test_suffix_parity_and_period_from_arbitrary_start():
    r=3;I=(1,2,4);A=(2,3,4)
    cols=(I,I,A,A);bias=(1,4,2,2)
    chart=SimpleNamespace(bits=r,columns=cols,biases=bias,encode=lambda x:[(x>>j)&1 for j in range(r)]+[1])
    goals=[3,5]
    oracle,metrics=_compile_suffix_oracle(chart,list(enumerate(goals)),100,lambda:None)
    assert len(oracle.profiles)<100
    for start in range(1<<r):
        states={start}
        for length in range(19):
            assert oracle.feasible(start,length,lambda:None)==bool(states&set(goals))
            states={_apply(A,x)^b for x in states for A,b in zip(cols,bias)}


def test_public_matrix_normal_window_exact_count_and_paths(tmp_path):
    from multigpubfs import open_session
    from multigpubfs.binary_matrix_hull import compile_binary_matrix_hull
    r=30;I=tuple(1<<j for j in range(r));A=list(I);A[0]=2;A[1]=3
    graph=_graph([I]*r+[tuple(A)],[1<<j for j in range(r)]+[1],Random(4))
    hull=compile_binary_matrix_hull(graph,lambda:None);target=hull.decode([1]*r+[1])
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.solve(graph,targets=[target],goal_mode="window",extra_steps=1,max_paths=1)
    assert result.report["backend"]=="analytic_binary_affine_normal_window"
    assert result.report["d_min"]==14
    assert result.report["exact_window_word_count"]>0
    assert result.report["normal_form_suffix_profiles"]<15
    assert result.report["status"]=="INCOMPLETE"
    paths=list(result.iter_paths());assert len(paths)==1
    state=graph.start
    for g in paths[0]["generator_ids"]:state=graph.successor(state,g)
    assert state==target


def test_arbitrary_shared_suffix_and_stream():
    rng=Random(409)
    for _ in range(60):
        r=rng.randrange(2,5);I=tuple(1<<j for j in range(r))
        cols=[I,I];bias=[rng.randrange(1,1<<r),0]
        for __ in range(2):
            A=_invertible(r,rng,r)
            if A==I:A=tuple(v^(2 if i==0 else 0) for i,v in enumerate(A))
            cols.append(A);bias.append(rng.randrange(1<<r))
        chart=SimpleNamespace(bits=r,columns=tuple(cols),biases=tuple(bias),
                              encode=lambda x:[(x>>j)&1 for j in range(r)]+[1])
        root=0
        for __ in range(2):g=rng.randrange(len(cols));root=_apply(cols[g],root)^bias[g]
        goals=list(dict.fromkeys([root,rng.randrange(1<<r)]));targets=list(enumerate(goals))
        window=compile_binary_normal_window(chart,targets,2,lambda:None)
        assert window is not None and window.proof.result is not None
        maximum=window.proof.result[0]+2
        oracle,_=_compile_suffix_oracle(chart,targets,maximum,lambda:None)
        for start in range(1<<r):
            states={start}
            for length in range(maximum+1):
                assert oracle.feasible(start,length,lambda:None)==bool(states&set(goals))
                states={_apply(A,x)^b for x in states for A,b in zip(cols,bias)}
        for length in range(maximum+1):
            exact=[]
            for word in product(range(len(cols)),repeat=length):
                x=0
                for g in word:x=_apply(cols[g],x)^bias[g]
                if x in goals:exact.append((word,goals.index(x)))
            assert Counter(window.candidates(length,lambda:None))==Counter(exact)


def test_general_shared_group_public_window(tmp_path):
    from multigpubfs import open_session
    from multigpubfs.binary_matrix_hull import compile_binary_matrix_hull
    from multigpubfs.binary_affine_order import shared_affine_group_bound
    r=30;I=tuple(1<<j for j in range(r));A=list(I);A[:2]=[2,3];B=list(I);B[:2]=[2,1]
    graph=_graph([I]*r+[tuple(A),tuple(B)],[1<<j for j in range(r)]+[1,0],Random(84))
    hull=compile_binary_matrix_hull(graph,lambda:None)
    priority=shared_affine_group_bound(hull,lambda:None)
    assert priority is not None and priority["macro_upper"]<1<<r
    target=graph.successor(graph.successor(graph.start,3),4)
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.solve(graph,targets=[target],goal_mode="window",extra_steps=2,max_paths=1)
    assert result.report["backend"]=="analytic_binary_affine_normal_window"
    assert result.report["normal_form_shared_group"]==priority
    assert result.report["exact_window_word_count"]>0
    assert result.report["d_min"]==2 and result.report["status"]=="INCOMPLETE"
    assert len(list(result.iter_paths()))==1


def test_normal_window_proven_unreachable_and_invalid_length():
    import pytest
    I=(1,2,4);A=(2,1,4);B=(3,2,4)
    chart=SimpleNamespace(bits=3,columns=(I,A,B),biases=(1,0,0),
                          encode=lambda x:[(x>>j)&1 for j in range(3)]+[1])
    window=compile_binary_normal_window(chart,[(0,4)],2,lambda:None)
    assert window is not None and window.proof.result is None and window.exact_count==0
    assert list(window.candidates(1,lambda:None))==[]
    reachable=compile_binary_normal_window(chart,[(0,1)],2,lambda:None)
    with pytest.raises(ValueError,match="BINARY_NORMAL_WINDOW_SUFFIX_LENGTH"):
        list(reachable.candidates(4,lambda:None))
