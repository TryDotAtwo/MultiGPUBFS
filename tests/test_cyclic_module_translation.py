from itertools import product
from math import gcd,prod
from collections import Counter
import random
import pytest

from multigpubfs import GraphDefinition
from multigpubfs.cyclic_module_translation import CyclicModuleTranslationLayers
from multigpubfs.incoming_credit import _modular_reduce
from multigpubfs.workload_geometry import CyclicTranslationLayers,MatrixTranslationProductLayers


def translation(q,vectors,start=None):
    n=len(vectors[0])+1;ops=[]
    for vector in vectors:
        a=[int(i//n==i%n) for i in range(n*n)]
        for i,x in enumerate(vector):a[i*n+n-1]=x
        ops.append((a,q))
    return GraphDefinition.matrix(n,1,ops,[0]*(n-1)+[1] if start is None else start)


def test_optional_column_map_is_unimodular_and_reduces_rectangular_ring():
    rng=random.Random(419)
    for q in (2,3,4,6,9,12):
        for n,c in ((1,3),(3,1),(2,3),(3,2),(3,3)):
            for _ in range(8):
                a=tuple(rng.randrange(q) for _ in range(n*c))
                kernel,d,u,_,v=_modular_reduce(a,n,q,columns=c,transform=True,column_transform=True)
                assert kernel==_modular_reduce(a,n,q,columns=c)[0]
                for i in range(n):
                    for j in range(c):
                        assert sum(u[i][k]*a[k*c+l]*v[l][j] for k in range(n) for l in range(c))%q==(d[i] if i==j else 0)
                # Independent image count, with zero and nonunit pivots.
                image={tuple(sum(a[i*c+j]*x[j] for j in range(c))%q for i in range(n))
                       for x in product(range(q),repeat=c)}
                assert len(image)==prod(q//gcd(q,x) for x in d)==q**c//kernel
                for matrix,width in ((u,n),(v,c)):
                    assert len({tuple(sum(row[j]*x[j] for j in range(width))%q for row in matrix)
                                for x in product(range(q),repeat=width)})==q**width


def test_mixed_torsion_overlapping_physical_supports_and_all_targets():
    # Both existing physical-support/primitive-line solvers decline this
    # action. <(1,1)> has order 12; <(4,8)> has order 3, independent.
    graph=translation(12,[(1,1),(4,8),(8,4),(2,2),(0,0),(4,8)],start=[3,5,1])
    assert CyclicTranslationLayers.compile(graph) is None
    assert MatrixTranslationProductLayers.compile(graph) is None
    plan=CyclicModuleTranslationLayers.compile(graph)
    assert plan is not None and plan.orders==(12,3) and plan.domain==36
    exact=graph.exact_layers(1000)
    assert plan.layer_sizes()==tuple(map(len,exact))
    reached={tuple(x):d for d,layer in enumerate(exact) for x in layer}
    for d,layer in enumerate(exact):
        assert set(plan.iter_layer_states(d))==set(map(tuple,layer))
        for state in layer:
            assert plan.decode(plan.encode(state))==tuple(state)
            result=plan.nearest([(0,state)],lambda:None)
            assert result[0]==d
            current=graph.start;word=tuple(result[3])
            for label in word:current=graph.successor(current,label)
            assert tuple(current)==tuple(state) and len(word)==d
    for x in product(range(12),repeat=2):
        state=(*x,1)
        assert (plan._coefficients(state) is not None)==(state in reached)


def test_random_direct_sums_after_invertible_basis_changes():
    rng=random.Random(66219)
    for q in (4,6,8,9,10,12):
        divisors=[d for d in range(1,q) if q%d==0]
        for _ in range(12):
            n=3;basis=[[int(i==j) for j in range(n)] for i in range(n)]
            for _ in range(6):
                i,j=rng.sample(range(n),2);k=rng.randrange(q)
                basis[i]=[(x+k*y)%q for x,y in zip(basis[i],basis[j])]
            ds=[rng.choice(divisors) for _ in range(n)]
            vectors=[tuple(basis[i][j]*ds[j]%q for i in range(n)) for j in range(n)]
            extra=[tuple(x*2%q for x in v) for v in vectors]
            graph=translation(q,vectors+extra+[(0,)*n])
            plan=CyclicModuleTranslationLayers.compile(graph)
            assert plan and plan.domain==prod(q//d for d in ds)
            exact=graph.exact_layers(2000);assert plan.layer_sizes()==tuple(map(len,exact))
            for d,layer in enumerate(exact):
                assert set(plan.iter_layer_states(d))==set(map(tuple,layer))
                for x in layer:assert plan.decode(plan.encode(x))==tuple(x)


def test_reject_global_dependency_despite_pairwise_trivial_intersections():
    # Three different order-2 lines in F2^2 have pairwise trivial
    # intersections, but the third is the sum of the first two.
    graph=translation(6,[(3,0),(0,3),(3,3)])
    assert CyclicModuleTranslationLayers.compile(graph) is None


def test_coprime_torsion_can_have_more_factors_than_coordinates():
    graph=translation(6,[(2,),(3,),(4,)])
    plan=CyclicModuleTranslationLayers.compile(graph)
    assert plan.orders==(3,2) and plan.domain==6
    assert len(plan.reduction_blocks)==1
    assert plan.layer_sizes()==tuple(map(len,graph.exact_layers(20)))
    for rank in range(6):assert plan.encode(plan.decode(rank))==rank


def test_nonlinear_on_reachable_shift_span_refuses_translation_proof():
    graph=GraphDefinition.matrix(2,1,[([1,1,0,1],12),([2,0,0,1],12)],[0,1])
    assert CyclicModuleTranslationLayers.compile(graph) is None


def test_large_dense_nonuniform_product_and_public_traversal(tmp_path):
    from multigpubfs.api import open_session
    q,n=60,32
    orders=([2,3,4,5,6,10,12,15,20,30,60]*3)[:n]
    # I + uv^T, v^Tu=0, is invertible over every residue ring.
    vectors=[tuple((int(i==j)+(1 if j%2==0 else -1))*(q//order)%q
                   for i in range(n)) for j,order in enumerate(orders)]
    graph=translation(q,vectors)
    assert CyclicTranslationLayers.compile(graph) is None
    assert MatrixTranslationProductLayers.compile(graph) is None
    plan=CyclicModuleTranslationLayers.compile(graph)
    expected=[1]
    for order in orders:
        out=[0]*(len(expected)+order-1)
        for i,x in enumerate(expected):
            for j in range(order):out[i+j]+=x
        expected=out
    assert plan.domain==prod(orders)==1692665944473600000000000000000
    assert plan.layer_sizes()==tuple(expected) and len(expected)==410
    for rank in (0,1,plan.domain//2,plan.domain-1):
        assert plan.encode(plan.decode(rank))==rank
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.traverse(graph)
    assert result.bfs_completed and result.layer_sizes==expected
    assert result.report["backend"]=="analytic_cyclic_module_translation"


def test_public_nearest_and_labelled_window_with_aliases(tmp_path):
    pytest.importorskip("pyarrow")
    from multigpubfs.api import open_session
    graph=translation(12,[(1,1),(4,8),(8,4),(2,2),(0,0),(4,8)],start=[3,5,1])
    targets=[graph.successor(graph.start,1),graph.successor(graph.start,0),[0,0,0]]
    expected=Counter()
    for length in (1,2,3):
        for word in product(range(graph.generator_count),repeat=length):
            state=graph.start
            for label in word:state=graph.successor(state,label)
            if state in targets:expected[targets.index(state),word]+=1
    with open_session(gpus=1,output_root=tmp_path) as session:
        traversal=session.traverse(graph,save_all_states=True)
        nearest=session.solve(graph,targets=targets)
        window=session.solve(graph,targets=targets,goal_mode="window",extra_steps=2)
    def records(result):
        return Counter((row["target_index"],tuple(row["generator_ids"])) for row in result.iter_paths())
    assert traversal.report["backend"]==nearest.report["backend"]==window.report["backend"]=="analytic_cyclic_module_translation"
    for d,layer in enumerate(graph.exact_layers(1000)):
        assert set(traversal.iter_states(d))==set(map(tuple,layer))
    assert nearest.report["d_min"]==window.report["d_min"]==1
    assert records(nearest)<=expected and sum(records(nearest).values())==1
    assert records(window)==expected
