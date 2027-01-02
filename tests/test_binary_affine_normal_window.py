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
