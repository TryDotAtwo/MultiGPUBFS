from itertools import product
from math import prod
import random
import pytest
from multigpubfs.fitting_coupled_product import compile_fitting_coupled_product,_fitting,_module,_vectors
from multigpubfs.affine_action_product import AffineActionProductLayers
from multigpubfs.matrix_coupled_layers import compile_coupled_matrix_layers
from test_affine_action_product import dense_affine


def shared_graph(q,n=2):
    eye=lambda:[[int(i==j) for j in range(n)] for i in range(n)]
    labels=[]
    for i in range(n):
        b=[0]*n;b[i]=1;labels.append((eye(),b))
    A=eye()
    for i in range(n):A[i][i]=0 if i%2==0 else -1
    labels.append((A,[1]*n))
    return dense_affine(q,n,labels)


@pytest.mark.parametrize("q",[3,4,5,6,8,12])
def test_dense_hidden_shared_actions(q):
    graph=shared_graph(q)
    assert AffineActionProductLayers.compile(graph) is None
    assert compile_coupled_matrix_layers(graph) is None
    plan=compile_fitting_coupled_product(graph)
    assert plan and plan.domain==q*q and len(plan.hull_orders)>=2
    exact=graph.exact_layers(q*q)
    assert plan.layer_sizes()==tuple(map(len,exact))
    for d,layer in enumerate(exact):
        assert set(plan.iter_layer_states(d))==set(map(tuple,layer))


def test_invariance_required_for_fitting_partition():
    q,n=5,2
    H=_module(q,n,[(1,0),(0,1)],lambda:None)
    T=lambda x:(0,x[1])
    # Off-diagonal delta sends the stable image to the kernel.
    op=(((1,1),),())
    assert _fitting(H,n,q,T,(op,),lambda:None) is None
    split=_fitting(H,n,q,T,(((),()),),lambda:None)
    assert split is not None
    assert sorted(m.image.cardinality for m in split[:2])==[5,5]


def test_random_fitting_images_against_enumeration():
    r=random.Random(27664)
    for q in (4,6,8,9,12):
        for _ in range(25):
            n=2
            H=_module(q,n,[(1,0),(0,1)],lambda:None)
            A=tuple(tuple(r.randrange(q) for _ in range(n)) for _ in range(n))
            T=lambda v:tuple(sum(a*b for a,b in zip(row,v))%q for row in A)
            states=set(product(range(q),repeat=n));image=states
            while True:
                following={T(v) for v in image}
                if following==image:break
                image=following
            split=_fitting(H,n,q,T,(),lambda:None)
            if len(image) in (1,len(states)):assert split is None;continue
            assert split is not None
            im,ker,k=split
            def power(v):
                for _ in range(k):v=T(v)
                return v
            kernel={v for v in states if power(v)==(0,0)}
            assert im.image.cardinality==len(image) and ker.image.cardinality==len(kernel)
            assert {v for v in states if im.image.contains(v,1)}==image
            assert {v for v in states if ker.image.contains(v,1)}==kernel

def reflection_graph(q,n):
    eye=lambda:[[int(i==j) for j in range(n)] for i in range(n)]
    labels=[]
    for i in range(n):
        b=[0]*n;b[i]=1;labels.append((eye(),b))
    labels.append(([[-int(i==j) for j in range(n)] for i in range(n)],[0]*n))
    return dense_affine(q,n,labels)


def test_bias_invariant_modules_when_fitting_has_no_split():
    graph=reflection_graph(7,4)
    assert AffineActionProductLayers.compile(graph) is None
    assert compile_coupled_matrix_layers(graph) is None
    plan=compile_fitting_coupled_product(graph)
    assert plan and plan.domain==7**4
    assert plan.splits[0]["operator"]=="invariant-bias-span"
    exact=graph.exact_layers(7**4)
    assert plan.layer_sizes()==tuple(map(len,exact))
    for d,layer in enumerate(exact):
        assert set(plan.iter_layer_states(d))==set(map(tuple,layer))


def test_large_shared_reflection_via_public_api(tmp_path):
    from multigpubfs.api import open_session
    from collections import Counter
    from time import perf_counter
    q,n=7,24;graph=reflection_graph(q,n)
    # Zero shared reflections gives positive-only distance a. One
    # reflection permits each coordinate to pick its sign independently;
    # two or more cannot lower that unit-step cost b.
    histogram=Counter({(0,0):1})
    for _ in range(n):
        following=Counter()
        for (a,b),count in histogram.items():
            for x in range(q):following[a+x,b+min(x,q-x)]+=count
        histogram=following
    expected=Counter()
    for (a,b),count in histogram.items():expected[min(a,1+b)]+=count
    began=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as session:r=session.traverse(graph)
    elapsed=perf_counter()-began
    assert r.bfs_completed and r.layer_sizes==[expected[d] for d in range(max(expected)+1)]
    assert sum(r.layer_sizes)==q**n
    assert r.report["backend"]=="analytic_fitting_coupled_product"
    assert r.report["fitting_coupled_product"]["hull_orders"]==[q]*n
    print("exact CPU API",elapsed,"states",q**n,"layers",len(r.layer_sizes),
          "profiles",r.report["coupled_matrix_profiles"],"factor states",r.report["coupled_matrix_factor_states"])


def test_public_fitting_archive(tmp_path):
    pytest.importorskip("pyarrow")
    from multigpubfs.api import open_session
    graph=shared_graph(6)
    with open_session(gpus=1,output_root=tmp_path) as session:r=session.traverse(graph,save_all_states=True)
    assert r.bfs_completed and r.report["backend"]=="analytic_fitting_coupled_product"
    for d,layer in enumerate(graph.exact_layers(36)):
        assert set(r.iter_states(d))==set(map(tuple,layer))
