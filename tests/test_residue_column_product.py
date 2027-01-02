from itertools import product
from collections import Counter
from time import perf_counter
import pytest
from multigpubfs import GraphDefinition
from multigpubfs.residue_column_product import compile_residue_column_chart
from multigpubfs.affine_action_product import AffineActionProductLayers
from test_affine_action_product import factors


def expanded(q,scales,n=4):
    graph=factors(q,n,True)
    moves=[(g["matrix"],g["modulo"]) for g in graph._data["action"]["generators"]]
    start=[x*a%q for x in graph.start for a in scales]
    return GraphDefinition.matrix(n+1,len(scales),moves,start)


def test_nonunit_columns_no_single_original_column_spans():
    graph=expanded(12,[4,8,6,0])
    chart=compile_residue_column_chart(graph,lambda:None)
    assert chart is not None and chart.selected==(0,2)
    for layer in graph.exact_layers(81):
        for state in layer:
            reduced=chart.project(state)
            assert chart.expand(reduced)==list(state)
            for label in range(graph.generator_count):
                assert chart.expand(chart.graph.successor(reduced,label))==graph.successor(state,label)
    plan=AffineActionProductLayers.compile(graph)
    assert plan is not None and plan.chart.selected==(0,2)
    for depth,layer in enumerate(graph.exact_layers(81)):
        assert set(plan.iter_layer_states(depth))==set(map(tuple,layer))
        for state in layer:
            witness=plan.nearest([(0,tuple(state))],lambda:None)
            cur=graph.start;word=tuple(witness[3])
            for label in word:cur=graph.successor(cur,label)
            assert tuple(cur)==tuple(state) and len(word)==depth==witness[0]
    invalid=graph.start.copy();invalid[1]=1
    assert plan.nearest([(0,tuple(invalid))],lambda:None) is None


def test_independent_original_nonunit_columns_cannot_be_removed():
    graph=GraphDefinition.matrix(1,2,[([1],6),([5],6)],[2,3])
    assert compile_residue_column_chart(graph,lambda:None) is None


def test_large_redundant_composite_columns_public(tmp_path):
    from multigpubfs.api import open_session
    graph=expanded(12,[4,6,8,0]*256+[4])
    began=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.traverse(graph)
    elapsed=perf_counter()-began
    assert result.bfs_completed and result.layer_sizes==[1,4,10,16,19,16,10,4,1]
    assert result.report["backend"]=="analytic_affine_action_product"
    proof=result.report["affine_action_product"]["column_reduction"]
    assert proof["original_elements"]==5125 and proof["reduced_elements"]==10
    print("CPU full API",elapsed,"original",graph.state_elements,"reduced",proof["reduced_elements"])

def test_unit_order_dominates_proper_power_columns():
    graph=GraphDefinition.matrix(1,3,[([1],12),([5],12)],[4,6,1])
    chart=compile_residue_column_chart(graph,lambda:None)
    assert chart is not None and chart.selected==(2,)

def test_random_column_reconstruction_or_decline():
    import random
    r=random.Random(7244)
    for q in (4,6,8,9,12,15):
        for _ in range(20):
            n,c=r.randrange(1,4),r.randrange(3,8)
            A=[r.randrange(q) for _ in range(n*n)]
            seed=[r.randrange(q) for _ in range(n*c)]
            graph=GraphDefinition.matrix(n,c,[(A,q)],seed)
            chart=compile_residue_column_chart(graph,lambda:None)
            if chart is None:continue
            state=graph.start
            for _ in range(6):
                z=chart.project(state)
                assert chart.expand(z)==list(state)
                assert chart.expand(chart.graph.successor(z,0))==graph.successor(state,0)
                state=graph.successor(state,0)

def test_public_projected_archive_and_window(tmp_path):
    pytest.importorskip("pyarrow")
    from multigpubfs.api import open_session
    graph=expanded(12,[4,8,6,0])
    targets=[graph.successor(graph.start,0),graph.successor(graph.start,2)]
    invalid=graph.start.copy();invalid[1]=1;targets.append(invalid)
    expected=Counter()
    for length in (1,2,3):
        for word in product(range(graph.generator_count),repeat=length):
            state=graph.start
            for label in word:state=graph.successor(state,label)
            if state in targets:expected[targets.index(state),word]+=1
    with open_session(gpus=1,output_root=tmp_path) as session:
        traversal=session.traverse(graph,save_all_states=True)
        window=session.solve(graph,targets=targets,goal_mode="window",extra_steps=2)
    assert traversal.report["backend"]==window.report["backend"]=="analytic_affine_action_product"
    assert traversal.report["affine_action_product"]["column_reduction"]["reduced_elements"]==10
    for d,layer in enumerate(graph.exact_layers(81)):
        assert set(traversal.iter_states(d))==set(map(tuple,layer))
    assert Counter((r["target_index"],tuple(r["generator_ids"])) for r in window.iter_paths())==expected
