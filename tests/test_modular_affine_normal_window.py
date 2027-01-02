from itertools import product
from random import Random
from collections import Counter
from multigpubfs.modular_affine_chart import compile_modular_affine_chart,apply,add
from multigpubfs.modular_affine_normal_window import compile_modular_normal_window
from test_modular_affine_normal_nearest import graph_affine


def test_modular_exact_windows_and_arbitrary_suffixes():
    rng=Random(771)
    for q,d in [(4,1),(6,2),(8,2),(9,3),(12,2),(12,4)]:
        A=((1,1),(0,1));B=((1,0),(1,1))
        g=graph_affine(q,(d,d),[(A,(d,0)),(B,(0,d))])
        chart=compile_modular_affine_chart(g,lambda:None)
        target=g.successor(g.successor(g.start,0),1)
        other=g.successor(g.start,rng.randrange(g.generator_count))
        targets=list(enumerate(tuple(v) for v in [target,other]))
        plan=compile_modular_normal_window(chart,targets,2,lambda:None)
        assert plan is not None and plan.proof.result is not None
        limit=plan.proof.result[0]+2
        for length in range(limit+1):
            exact=[]
            for word in product(range(g.generator_count),repeat=length):
                x=g.start
                for label in word:x=g.successor(x,label)
                for i,y in targets:
                    if tuple(x)==y:exact.append((word,i))
            assert Counter(plan.candidates(length,lambda:None))==Counter(exact)


def test_public_modular_window_near(tmp_path):
    from multigpubfs import open_session
    q=12;r=12;div=[2,2]+[1]*(r-2);A=[[int(i==j) for j in range(r)] for i in range(r)];A[0][1]=1
    graph=graph_affine(q,div,[(tuple(map(tuple,A)),(2,)+(0,)*(r-1))])
    target=graph.successor(graph.successor(graph.start,r-2),r-1)
    with open_session(gpus=1,output_root=tmp_path) as s:
        result=s.solve(graph,targets=[target],goal_mode="window",extra_steps=2,max_paths=1,max_seconds=30)
    assert result.report["backend"]=="analytic_modular_affine_normal_window" and result.report["d_min"]==2
    assert result.report["status"]=="INCOMPLETE" and len(list(result.iter_paths()))==1


def test_mixed_return_orders_and_identity_padding():
    from multigpubfs import GraphDefinition
    from multigpubfs.modular_affine_normal_window import compile_modular_suffix
    q=12;div=(2,4,3);A=((1,1,0),(0,1,0),(0,0,1));B=((1,0,0),(2,1,0),(0,0,1))
    g=graph_affine(q,div,[(A,(2,0,0)),(B,(0,4,3))])
    for identity in (False,True):
        if identity:
            n=g.state_elements;raw=g.to_dict()["action"]["generators"]
            g=GraphDefinition.matrix(n,1,[(m["matrix"],q) for m in raw]+[([int(i==j) for i in range(n) for j in range(n)],q)],g.start)
        chart=compile_modular_affine_chart(g,lambda:None)
        target=tuple(g.successor(g.start,0));want=chart.encode(target)
        oracle,_=compile_modular_suffix(chart,[(0,target)],6,lambda:None)
        assert oracle.period==(1 if identity else 3)
        for start in product(*[range(0,q,d) for d in div]):
            states={start}
            for length in range(5):
                assert oracle.feasible(start,length,lambda:None)==(want in states)
                states={add(apply(A,x,div,q),b,q) for x in states for A,b in zip(chart.columns,chart.biases)}
