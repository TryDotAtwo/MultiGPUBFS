from collections import Counter
from itertools import product
from math import prod
from random import Random

from multigpubfs import GraphDefinition,open_session
from multigpubfs.regular_abelian_translation_layers import compile_regular_abelian_translation_layers
from multigpubfs.structural_storage import ProofStorage


def dense_multiplicative_graph(n,q=31,order=5):
    a=next(x for x in range(2,q) if pow(x,order,q)==1 and
           all(pow(x,k,q)!=1 for k in range(1,order)))
    # Determinant of I+J is n+1; choose an independent control.
    from math import gcd
    assert gcd(n+1,order)==1
    moves=[]
    for j in range(n):
        A=[0]*(n*n)
        for i in range(n):A[i*n+i]=pow(a,1+(i==j),q)
        moves.append((A,q))
    return GraphDefinition.matrix(n,1,moves,[1]*n)


def layer_polynomial(orders):
    h=[1]
    for m in orders:
        child=[0]*(len(h)+m-1)
        for i,v in enumerate(h):
            for j in range(m):child[i+j]+=v
        h=child
    return tuple(h)


def test_public_dense_shared_actions_find_translation_basis(tmp_path):
    g=dense_multiplicative_graph(20)
    with open_session(gpus=1,output_root=tmp_path) as session:
        r=session.bfs(g,max_seconds=12)
    assert r.bfs_completed
    assert tuple(r.layer_sizes)==layer_polynomial([5]*20)
    assert r.num_vertices()==5**20
    facts=r.report["coupled_matrix_group_cross_orbit"][0]
    assert facts["method"]=="regular_abelian_translation_direct_sum"
    assert facts["subgroup_cardinality"]==5**20
    assert len(r.last_layer())==1


def test_exact_physical_archive_small_shared_translations(tmp_path):
    g=dense_multiplicative_graph(3)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g,save_all_states=True)
    ref=g.exact_layers(125)
    assert tuple(r.layer_sizes)==tuple(map(len,ref))
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))


def test_nonlinear_numbering_noncyclic_local_factors_independent_global_words():
    # Physical local alphabets are arbitrary relabelings of Z/2 x Z/6.
    # Three factors have independent global directions from lower
    # triangular inter-factor changes; all local maps are actual maps.
    rng=Random(152);n=3;orders=(2,6)
    states=list(product(*(range(d) for d in orders)));rows=[];codes=[]
    for f in range(n):
        x=states.copy();rng.shuffle(x);i=x.index((0,0));x[0],x[i]=x[i],x[0]
        codes.append(x);rows.append(tuple((f*100+j,) for j in range(len(x))))
    moves=[]
    for axis,m in enumerate(orders):
        for j in range(n):
            local=[]
            for f,x in enumerate(codes):
                idx={v:i for i,v in enumerate(x)}
                local.append(tuple(idx[tuple((v+d*(i==axis))%orders[i]
                        for i,v in enumerate(s))] for s in x for d in [int(f<=j)]))
            moves.append(tuple(local))
    p=compile_regular_abelian_translation_layers(rows,moves,ProofStorage(None))
    assert p is not None and p.domain==12**n
    assert p.layer_sizes()==layer_polynomial([2]*n+[6]*n)
    # Independent original label traversal. Check every physical state.
    layer={(0,)*n};seen=set()
    for depth,count in enumerate(p.layer_sizes()):
        assert len(layer)==count
        assert set(p.iter_layer_states(depth))=={tuple(rows[f][j][0] for f,j in enumerate(s)) for s in layer}
        seen|=layer
        layer={tuple(m[x] for m,x in zip(g,s)) for s in layer for g in moves}-seen
    assert not layer


def test_dependent_generators_and_nontranslation_factor_decline():
    rows=[tuple((i,) for i in range(5))]*2
    def shift(d):return tuple((x+d)%5 for x in range(5))
    dependent=((shift(1),shift(1)),(shift(2),shift(2)))
    result=compile_regular_abelian_translation_layers(rows,dependent,ProofStorage(None))
    if result is not None:
        assert result.domain==5
        assert result.layer_sizes()==(1,2,2)


def test_dependent_shared_directions_compose_existing_additive_metric(tmp_path):
    base=dense_multiplicative_graph(12)
    q=31;n=base.state_elements;raw=base._data["action"]["generators"]
    moves=[(g["matrix"],q) for g in raw]
    for g in raw:
        a=g["matrix"];b=[0]*(n*n)
        for i in range(n):b[i*n+i]=a[i*n+i]**2%q
        moves.append((b,q))
    graph=GraphDefinition.matrix(n,1,moves,base.start)
    # On each independent C5 direction, literal steps 1 and 2 give
    # exact distance counts (1,2,2).
    h=[1]
    for _ in range(n):
        child=[0]*(len(h)+2)
        for i,w in enumerate(h):
            for j,v in enumerate((1,2,2)):child[i+j]+=w*v
        h=child
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(graph,max_seconds=12)
    assert r.bfs_completed and r.layer_sizes==h
    facts=r.report["coupled_matrix_group_cross_orbit"][0]
    assert facts["method"]=="regular_abelian_translation_product"
    assert facts["subgroup_cardinality"]==5**n


def test_regular_abelian_window_original_aliases_loops_and_targets():
    from multigpubfs.commuting_window import compile_commuting_window
    g=dense_multiplicative_graph(3);n=g.state_elements;raw=g._data["action"]["generators"];q=31
    moves=[(v["matrix"],q) for v in raw]+[(raw[0]["matrix"],q),([int(i==j) for i in range(n) for j in range(n)],q)]
    g=GraphDefinition.matrix(n,1,moves,g.start)
    targets=[(2,tuple(g.successor(g.start,0))),(7,tuple(g.successor(g.start,1))),(9,(0,0,0))]
    p=compile_commuting_window(g,targets,3)
    assert p is not None and p.backend=="analytic_regular_abelian_window"
    total=0
    for length in range(1,5):
        expected=[]
        for word in product(range(g.generator_count),repeat=length):
            state=g.start
            for label in word:state=g.successor(state,label)
            for idx,target in targets:
                if tuple(state)==target:expected.append((word,idx))
        actual=list(p.candidates(length,lambda:None))
        assert Counter(actual)==Counter(expected);total+=len(expected)
    assert p.exact_count==total


def test_public_regular_abelian_path_large_exact_count(tmp_path):
    g=dense_multiplicative_graph(20);target=g.start
    for label in range(10):target=g.successor(target,label)
    with open_session(gpus=1,output_root=tmp_path) as s:
        near=s.solve(g,targets=[target],goal_mode="nearest",max_paths=1)
        window=s.solve(g,targets=[target],goal_mode="window",extra_steps=1,max_paths=1)
    assert near.report["backend"]=="analytic_regular_abelian_nearest" and near.report["d_min"]==10
    assert near.report["status"]=="COMPLETE"
    assert window.report["backend"]=="analytic_regular_abelian_window"
    assert window.report["d_min"]==10 and window.report["exact_window_word_count"]==3628800
    assert window.report["commuting_window_lengths"]==[{"length":10,"count":3628800},{"length":11,"count":0}]
    assert window.report["status"]=="INCOMPLETE" and len(list(window.iter_paths()))==1


def test_dependent_shared_paths_preserve_labels_and_complete_windows(tmp_path):
    from multigpubfs.commuting_nearest import compile_commuting_nearest
    from multigpubfs.commuting_window import compile_commuting_window
    base=dense_multiplicative_graph(7)
    q=31;n=base.state_elements;raw=base._data["action"]["generators"]
    moves=[(v["matrix"],q) for v in raw]
    for v in raw:
        a=v["matrix"];b=[0]*(n*n)
        for i in range(n):b[i*n+i]=a[i*n+i]**2%q
        moves.append((b,q))
    moves += [moves[0],([int(i==j) for i in range(n) for j in range(n)],q)]
    g=GraphDefinition.matrix(n,1,moves,base.start)
    target=tuple(g.successor(g.start,n))
    other=tuple(g.successor(g.start,1))
    targets=[(2,target),(7,other),(9,(0,)*n)]
    nearest=compile_commuting_nearest(g,targets)
    assert nearest is not None
    assert nearest.regular_abelian_projected_receipt["subgroup_cardinality"]==5**n
    d,i,t,w=nearest.nearest(targets,lambda:None)
    assert (d,i,t,tuple(w))==(1,2,target,(n,))
    window=compile_commuting_window(g,targets,1)
    assert window is not None
    assert window.regular_abelian_projected_receipt["subgroup_cardinality"]==5**n
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[target,other,(0,)*n],goal_mode="window",extra_steps=1)
    expected=[]
    for length in (1,2):
        for word in product(range(g.generator_count),repeat=length):
            state=g.start
            for label in word:state=g.successor(state,label)
            if tuple(state) in (target,other):expected.append(tuple(word))
    actual=[tuple(p["generator_ids"]) for p in r.iter_paths()]
    assert Counter(actual)==Counter(expected)
    assert r.report["regular_abelian_projected_path"]["subgroup_cardinality"]==5**n
    assert r.report["exact_window_word_count"]==len(expected)
    assert r.report["status"]=="COMPLETE"


def test_projected_dependent_large_exact_count_and_distant_target(tmp_path):
    from math import factorial
    base=dense_multiplicative_graph(20)
    q=31;n=base.state_elements;raw=base._data["action"]["generators"]
    moves=[(v["matrix"],q) for v in raw]
    for v in raw:
        a=v["matrix"];b=[0]*(n*n)
        for i in range(n):b[i*n+i]=a[i*n+i]**2%q
        moves.append((b,q))
    g=GraphDefinition.matrix(n,1,moves,base.start);target=g.start;distant=g.start
    for i in range(n):
        distant=g.successor(distant,i+n)
        if i<10:target=g.successor(target,i+n)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[target,distant],goal_mode="window",extra_steps=1,max_paths=1)
    assert r.report["regular_abelian_projected_path"]["subgroup_cardinality"]==5**n
    assert r.report["d_min"]==10
    assert r.report["commuting_window_lengths"]==[
        {"length":10,"count":factorial(10)},
        {"length":11,"count":10*factorial(11)//2}]
    assert r.report["exact_window_word_count"]==factorial(10)+10*factorial(11)//2
    assert r.report["status"]=="INCOMPLETE" and len(list(r.iter_paths()))==1


def test_generic_independent_word_count_arbitrary_directed_factors():
    from multigpubfs.independent_window_counts import count_independent_product_windows
    class Plan:
        domain=6**4
        moves_by_label=((0,0),(0,0),(1,0),(2,1),(3,1),None)
        def window_start(self):return (0,0,0,0)
        def window_step(self,x,a):return (x+1)%6 if a==0 else min(x+1,5)
    targets=[(2,3,(),(1,1,0,0)),(1,5,(),(0,0,0,1)),(0,7,(),(0,0,0,0))]
    hist,work=count_independent_product_windows(Plan(),targets,4,lambda:None)
    oracle=[0]*5
    for n in range(5):
        for word in product(range(6),repeat=n):
            x=[0]*4
            for g in word:
                m=Plan.moves_by_label[g]
                if m is not None:
                    axis,a=m;x[axis]=Plan().window_step(x[axis],a)
            oracle[n]+=sum(tuple(x)==target[3] for target in targets)
    assert tuple(oracle)==hist and work<Plan.domain*5*6
