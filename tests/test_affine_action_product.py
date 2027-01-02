from collections import Counter
from itertools import product
from math import prod
import random
import pytest
from multigpubfs import GraphDefinition
from multigpubfs.affine_action_product import AffineActionProductLayers
from test_additive_translation_product import dense_vectors

def dense_affine(q,n,labels):
    # Conjugate affine action by an invertible dense rank-one perturbation.
    basis=dense_vectors(q,n)
    C=[[basis[j][i] for j in range(n)] for i in range(n)]
    B=[[(int(i==j)-(1 if j%2==0 else -1))%q for j in range(n)] for i in range(n)]
    moves=[]
    for A,b in labels:
        # Use sparse actual delta rows for construction of the test graph.
        delta=[(k,l,(A[k][l]-int(k==l))%q) for k in range(n) for l in range(n)
               if (A[k][l]-int(k==l))%q]
        mat=[(int(i==j)+sum(C[i][k]*a*B[l][j] for k,l,a in delta))%q
             for i in range(n) for j in range(n)]
        bias=[sum(a*x for a,x in zip(row,b))%q for row in C]
        full=[x for i in range(n) for x in (*mat[i*n:(i+1)*n],bias[i])]+[0]*n+[1]
        moves.append((full,q))
    return GraphDefinition.matrix(n+1,1,moves,[0]*n+[1])

def factors(q,n,aliases=False):
    labels=[]
    for i in range(n):
        # Includes singular reset with a bias and a reflection.
        for a,b in ((0,1),(-1,0)):
            A=[[int(k==j) for j in range(n)] for k in range(n)]
            A[i][i]=a;v=[0]*n;v[i]=b
            labels.append((A,v))
    if aliases:labels.extend([labels[0],([[int(i==j) for j in range(n)] for i in range(n)],[0]*n)])
    return dense_affine(q,n,labels)

@pytest.mark.parametrize("q",[3,4,6,12])
def test_dense_independent_singular_affine(q):
    graph=factors(q,4,True)
    plan=AffineActionProductLayers.compile(graph)
    assert plan and plan.domain==3**4
    assert plan.hull_orders==(q,)*4 and all(c.count==3 for c in plan.charts)
    exact=graph.exact_layers(81)
    assert tuple(map(len,exact))==plan.sizes
    for d,layer in enumerate(exact):
        assert set(plan.iter_layer_states(d))==set(map(tuple,layer))
        for state in layer:
            witness=plan.nearest([(0,tuple(state))],lambda:None)
            cur=graph.start;word=tuple(witness[3])
            for label in word:cur=graph.successor(cur,label)
            assert tuple(cur)==tuple(state) and len(word)==d==witness[0]
    reached={tuple(x) for layer in exact for x in layer}
    for state in product(range(q),repeat=4):
        target=(*state,1)
        assert (plan.nearest([(0,target)],lambda:None) is not None)==(target in reached)
    count=AffineActionProductLayers.compile(graph,paths=False)
    assert count.sizes==plan.sizes and not count.solve_blocks
    assert all(not f.parents and not f.incoming for f in count.components)

def test_interacting_labels_merge_but_do_not_force_independent_factor():
    q,n=6,4;labels=[]
    for i in range(n):
        A=[[int(k==j) for j in range(n)] for k in range(n)]
        b=[0]*n;b[i]=1
        if i==0:A[0][1]=1
        if i==2:A[2][3]=1
        labels.append((A,b))
    graph=dense_affine(q,n,labels)
    plan=AffineActionProductLayers.compile(graph)
    assert plan and sorted(c.count for c in plan.charts)==[q*q,q*q]
    assert plan.sizes==tuple(map(len,graph.exact_layers(q**n)))
    # A bridge between the two groups forces an inseparable block.
    A=[[int(k==j) for j in range(n)] for k in range(n)];A[0][2]=1
    graph=dense_affine(q,n,labels+[(A,[0]*n)])
    assert AffineActionProductLayers.compile(graph) is None

def test_public_exact_native_labels(tmp_path):
    pytest.importorskip("pyarrow")
    from multigpubfs.api import open_session
    graph=factors(6,4,True)
    targets=[graph.successor(graph.start,0),graph.successor(graph.start,2),[0]*5]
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
    assert all(r.report["backend"]=="analytic_affine_action_product" for r in (traversal,nearest,window))
    assert traversal.report["affine_action_product"]["factor_hull_orders"]==[6]*4
    assert traversal.report["affine_action_product"]["factor_reachable_orders"]==[3]*4
    for d,layer in enumerate(graph.exact_layers(81)):
        assert set(traversal.iter_states(d))==set(map(tuple,layer))
    def records(result):return Counter((r["target_index"],tuple(r["generator_ids"])) for r in result.iter_paths())
    assert nearest.report["d_min"]==window.report["d_min"]==1
    assert records(nearest)<=expected and sum(records(nearest).values())==1
    assert records(window)==expected

def test_large_dense_singular_product_counts(tmp_path):
    from multigpubfs.api import open_session
    from time import perf_counter
    # The additive hull is much larger than the true orbit. Every local
    # factor has exact distance vector [1,1,1] rather than q states.
    q,n=12,36;graph=factors(q,n)
    counts=[1]
    for _ in range(n):
        out=[0]*(len(counts)+2)
        for i,x in enumerate(counts):
            for j in range(3):out[i+j]+=x
        counts=out
    began=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as session:r=session.traverse(graph)
    elapsed=perf_counter()-began
    assert r.bfs_completed and r.layer_sizes==counts and sum(counts)==3**n
    assert r.report["backend"]=="analytic_affine_action_product"
    proof=r.report["affine_action_product"]
    assert proof["factor_hull_orders"]==[q]*n
    assert proof["factor_reachable_orders"]==[3]*n
    print("full CPU API seconds",elapsed,"states",sum(counts),"hull",q**n,"layers",len(counts),"proof",proof)

def test_same_coordinate_coprime_torsion_actions(tmp_path):
    from multigpubfs.api import open_session
    # U_0=4R, U_1=3R, R=Z/12. Both labels alter the same
    # coordinate but each resets only its own CRT component.
    graph=GraphDefinition.matrix(2,1,[([9,4,0,1],12),([4,3,0,1],12)],[0,1])
    plan=AffineActionProductLayers.compile(graph)
    assert plan and plan.domain==4 and sorted(plan.hull_orders)==[3,4]
    assert plan.sizes==(1,2,1)
    with open_session(gpus=1,output_root=tmp_path) as session:r=session.traverse(graph)
    assert r.report["backend"]=="analytic_affine_action_product"
    assert r.layer_sizes==[1,2,1]
    reached={tuple(x) for layer in graph.exact_layers(4) for x in layer}
    for x in range(12):
        assert (plan.nearest([(0,(x,1))],lambda:None) is not None)==((x,1) in reached)

def test_nonlinear_group_and_nonpairwise_translation_dependency():
    q,n=6,4
    eye=lambda:[[int(i==j) for j in range(n)] for i in range(n)]
    A=eye();A[2][2]=0
    labels=[(eye(),[1,0,0,0]),(eye(),[0,1,0,0]),(eye(),[1,1,0,0]),
            (A,[0,0,2,0]),(eye(),[0,0,0,3])]
    graph=dense_affine(q,n,labels);plan=AffineActionProductLayers.compile(graph)
    assert plan and sorted(plan.hull_orders)==[2,3,36]
    assert sorted(c.count for c in plan.charts)==[2,2,36]
    assert plan.sizes==tuple(map(len,graph.exact_layers(144)))
