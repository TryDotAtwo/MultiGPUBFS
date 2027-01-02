from collections import deque
from random import Random
from types import SimpleNamespace

from multigpubfs.binary_affine_normal_nearest import compile_binary_normal_nearest,_apply,single_shared_word_bound
from multigpubfs.permutation_binary_hull import compile_permutation_binary_hull
from test_permutation_binary_hull import truth_table_graph


def test_affine_normal_form_random_exact_nearest():
    rng=Random(804)
    for _ in range(120):
        r=rng.randrange(2,7);identity=tuple(1<<j for j in range(r))
        columns=[identity]*rng.randrange(1,r+1);biases=[rng.randrange(1,1<<r) for _ in columns]
        for _ in range(rng.randrange(1,4)):
            cols=list(identity)
            for __ in range(rng.randrange(1,r+1)):
                a,b=rng.sample(range(r),2);cols[a]^=cols[b]
            columns.append(tuple(cols));biases.append(rng.randrange(1<<r))
        if all(c==identity for c in columns):continue
        chart=SimpleNamespace(bits=r,columns=tuple(columns),biases=tuple(biases),
            encode=lambda x:[(x>>j)&1 for j in range(r)]+[1])
        def step(x,label):return _apply(columns[label],x)^biases[label]
        queue=deque([0]);d={0:0}
        while queue:
            x=queue.popleft()
            for g in range(len(columns)):
                y=step(x,g)
                if y not in d:d[y]=d[x]+1;queue.append(y)
        targets=tuple(enumerate(rng.sample(range(1<<r),min(4,1<<r))))
        plan=compile_binary_normal_nearest(chart,targets,lambda:None)
        assert plan is not None
        best=min((d[x],i,x) for i,x in targets if x in d) if any(x in d for _,x in targets) else None
        if best is None:assert plan.result is None
        else:
            assert plan.result[:3]==best
            z=0
            for g in plan.result[3]:z=step(z,g)
            assert (z,len(plan.result[3]))==(best[2],best[0])


def test_wide_permutation_normal_form_macro_bound():
    graph=truth_table_graph(5,blocks=6)
    chart=compile_permutation_binary_hull(graph)
    target=tuple(chart.decode([1]*chart.bits+[1]))
    plan=compile_binary_normal_nearest(chart,[(0,target)],lambda:None)
    assert single_shared_word_bound(chart,graph,lambda:None)==6
    assert plan.result[:2]==(6,0) and plan.facts["normal_form_macro_states"]<=6
    state=graph.start
    for g in plan.result[3]:state=graph.successor(state,g)
    assert tuple(state)==target


def test_public_affine_normal_form_nearest(tmp_path):
    from multigpubfs import open_session
    from multigpubfs.permutation_binary_paths import compile_binary_hull_path
    from time import perf_counter
    graph=truth_table_graph(5,blocks=6)
    chart=compile_permutation_binary_hull(graph)
    target=tuple(chart.decode([1]*chart.bits+[1]))
    options=compile_binary_hull_path(chart,[(0,target)],"nearest",15,perf_counter(),
        extra_steps=0,direction="forward",source_graph=graph,check=lambda:None)
    plan=options["_analytic_product"]
    assert plan.backend=="analytic_binary_affine_normal_nearest"
    assert plan.facts["normal_form_shared_macro_upper"]==6
    assert plan.facts["normal_form_macro_states"]==4
    # The public selector may retain an already cheaper structural route.
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.solve(graph,targets=[target],max_seconds=15)
    assert result.report["status"]=="COMPLETE"
    assert result.report["d_min"]==6
