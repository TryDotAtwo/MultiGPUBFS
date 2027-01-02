from collections import Counter
from itertools import product
from math import gcd,lcm,prod
import random

import pytest

from multigpubfs.additive_translation_product import AdditiveTranslationProductLayers,_finest_partition
from multigpubfs.cyclic_module_translation import CyclicModuleTranslationLayers
from multigpubfs.workload_geometry import CyclicTranslationLayers,MatrixTranslationProductLayers
from test_cyclic_module_translation import translation


def partitions(items):
    if not items:
        yield ();return
    first,*rest=items
    for p in partitions(rest):
        yield (first,)+p
        for i,group in enumerate(p):
            yield p[:i]+(group|first,)+p[i+1:]


def test_finest_partition_equals_all_valid_partitions():
    rng=random.Random(14529)
    for q in (2,3,4,5,6,8):
        values=[x for x in product(range(q),repeat=2) if any(x)]
        for _ in range(22):
            vectors=rng.sample(values,min(len(values),rng.randrange(2,6)))
            orders=tuple(lcm(*(q//gcd(q,x) for x in v)) for v in vectors)
            cache={0:{(0,0)}}
            def states(mask):
                if mask not in cache:
                    bit=mask&-mask;i=bit.bit_length()-1;v=vectors[i]
                    cache[mask]={tuple((a+t*b)%q for a,b in zip(x,v))
                                 for x in states(mask^bit) for t in range(orders[i])}
                return cache[mask]
            cardinality=lambda mask:len(states(mask))
            total=cardinality((1<<len(vectors))-1)
            valid=[tuple(sorted(p)) for p in partitions([1<<i for i in range(len(vectors))])
                   if prod(cardinality(m) for m in p)==total]
            size=max(map(len,valid));finest={p for p in valid if len(p)==size}
            actual=tuple(sorted(_finest_partition(orders,cardinality,lambda:None)))
            assert finest=={actual}


def dense_vectors(q,n):
    assert n%2==0
    # Invertible I+uv^T, v^Tu=0, works in every residue ring.
    return [tuple((int(i==j)+(1 if j%2==0 else -1))%q for i in range(n))
            for j in range(n)]


def coupled_pairs(q,n,aliases=False):
    basis=dense_vectors(q,n);labels=[]
    for i in range(0,n,2):
        labels += [basis[i],basis[i+1],tuple((a+b)%q for a,b in zip(basis[i],basis[i+1]))]
    if aliases:labels += [labels[0],(0,)*n,tuple(2*x%q for x in labels[0])]
    return translation(q,labels)


def test_dense_physical_support_with_forced_coupled_semantic_groups():
    q=6;graph=coupled_pairs(q,4,True)
    assert CyclicTranslationLayers.compile(graph) is None
    assert MatrixTranslationProductLayers.compile(graph) is None
    assert CyclicModuleTranslationLayers.compile(graph) is None
    plan=AdditiveTranslationProductLayers.compile(graph)
    assert plan and plan.domain==q**4
    assert [c.count for c in plan.charts]==[q*q,q*q]
    assert len(plan.charts[0].physical)>len(plan.components[0].seed)==2
    exact=graph.exact_layers(q**4)
    assert plan.layer_sizes()==tuple(map(len,exact))
    for d,layer in enumerate(exact):
        assert set(plan.iter_layer_states(d))==set(map(tuple,layer))
        for state in layer:
            local=plan._decompose(state,lambda:None)
            assert plan._lift(local,lambda:None)==tuple(state)
            witness=plan.nearest([(0,tuple(state))],lambda:None)
            word=tuple(witness[3]);cur=graph.start
            for label in word:cur=graph.successor(cur,label)
            assert len(word)==d==witness[0] and tuple(cur)==tuple(state)
    counts=AdditiveTranslationProductLayers.compile(graph,paths=False)
    assert counts.layer_sizes()==plan.layer_sizes() and not counts.solve_blocks
    assert all(not factor.parents for factor in counts.components)


def test_mixed_cyclic_and_coupled_subgroups_and_unreachable_targets():
    q,n=12,4;v=dense_vectors(q,n)
    labels=[v[0],v[1],tuple((a+b)%q for a,b in zip(v[0],v[1])),
            tuple(4*x%q for x in v[2]),tuple(3*x%q for x in v[3])]
    graph=translation(q,labels);plan=AdditiveTranslationProductLayers.compile(graph)
    assert sorted(c.count for c in plan.charts)==[3,4,144]
    exact=graph.exact_layers(2000);reached={tuple(x) for layer in exact for x in layer}
    assert plan.domain==len(reached)==1728
    for d,layer in enumerate(exact):
        assert set(plan.iter_layer_states(d))==set(map(tuple,layer))
    for target in product(range(q),repeat=n):
        state=(*target,1);local=plan._decompose(state,lambda:None)
        assert (local is not None)==(state in reached)


def test_nontranslation_and_indecomposable_fallback():
    from multigpubfs import GraphDefinition
    g=GraphDefinition.matrix(2,1,[([1,1,0,1],12),([2,0,0,1],12)],[0,1])
    assert AdditiveTranslationProductLayers.compile(g) is None
    # Pairwise dependence is insufficient: the third label is generated
    # by the first two, which share a proper cyclic subgroup.
    g=translation(4,[(1,0),(1,2),(0,2)])
    assert AdditiveTranslationProductLayers.compile(g) is None


@pytest.mark.parametrize("mixed",[False,True])
def test_public_count_archive_nearest_window(tmp_path,mixed):
    pytest.importorskip("pyarrow")
    from multigpubfs.api import open_session
    if mixed:
        v=dense_vectors(4,4)
        graph=translation(4,[v[0],v[1],tuple((a+b)%4 for a,b in zip(v[0],v[1])),
                            tuple(2*x%4 for x in v[2]),v[3],v[3],(0,)*4])
    else:graph=coupled_pairs(4,4,True)
    targets=[graph.successor(graph.start,0),graph.successor(graph.start,3),[0]*5]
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
    assert all(r.report["backend"]=="analytic_additive_translation_product" for r in (traversal,nearest,window))
    for d,layer in enumerate(graph.exact_layers(256)):
        assert set(traversal.iter_states(d))==set(map(tuple,layer))
    def records(result):return Counter((r["target_index"],tuple(r["generator_ids"])) for r in result.iter_paths())
    assert nearest.report["d_min"]==window.report["d_min"]==1
    assert records(nearest)<=expected and sum(records(nearest).values())==1
    assert records(window)==expected


def test_large_dense_coupled_product_counts_through_ordinary_api(tmp_path):
    from multigpubfs.api import open_session
    q,n=12,48;graph=coupled_pairs(q,n)
    assert CyclicTranslationLayers.compile(graph) is None
    assert MatrixTranslationProductLayers.compile(graph) is None
    assert CyclicModuleTranslationLayers.compile(graph) is None
    # In each hidden pair, (1,0),(0,1),(1,1) imply d(x,y)=max(x,y).
    expected=[1]
    for _ in range(n//2):
        out=[0]*(len(expected)+q-1)
        for i,x in enumerate(expected):
            for j in range(q):out[i+j]+=x*(2*j+1)
        expected=out
    with open_session(gpus=1,output_root=tmp_path) as session:r=session.traverse(graph)
    assert r.bfs_completed and r.layer_sizes==expected and sum(expected)==q**n
    assert r.report["backend"]=="analytic_additive_translation_product"
    proof=r.report["additive_translation_product"]
    assert proof["factor_orders"]==[q*q]*(n//2)
    assert proof["factor_coordinate_widths"]==[2]*(n//2)
