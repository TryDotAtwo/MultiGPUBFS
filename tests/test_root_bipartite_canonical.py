from itertools import permutations,product
from collections import defaultdict
from multigpubfs.root_bipartite_canonical import canonical_root_matrix


def test_all_binary_square_states_root_identity():
    n=3
    root=tuple(int(i==j) for i in range(n) for j in range(n))
    perms=tuple(permutations(range(n)))
    classes={}
    for state in product(range(2),repeat=n*n):
        key,aut=canonical_root_matrix(root,state,n,n,(tuple(range(n)),))
        lifts={tuple(state[p[i]*n+p[j]] for i in range(n) for j in range(n)) for p in perms}
        assert aut*len(lifts)==len(perms)
        expected=min(lifts)
        if expected in classes:
            assert classes[expected]==key
        else:
            classes[expected]=key
    assert len(classes)==len(set(classes.values()))


def test_rectangular_root_with_duplicate_columns():
    n,m=2,4
    root=(1,1,0,0,0,0,1,1)
    # Each repeated root column is still repeated after every left action.
    perms=[]
    for p in permutations(range(n)):
        for q in permutations(range(m)):
            if tuple(root[p[i]*m+q[j]] for i in range(n) for j in range(m))==root:
                perms.append((p,q))
    classes={}
    for a,b,c,d in product(range(2),repeat=4):
        state=(a,a,b,b,c,c,d,d)
        key,aut=canonical_root_matrix(root,state,n,m,((0,1),))
        lifts={tuple(state[p[i]*m+q[j]] for i in range(n) for j in range(m)) for p,q in perms}
        assert aut*len(lifts)==len(perms)
        expected=min(lifts)
        assert classes.setdefault(expected,key)==key
    assert len(classes)==len(set(classes.values()))


def test_matrix_conjugation_distinct_root_rows():
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.root_bipartite_canonical import matrix_conjugate_reference
    n=3
    root=[int(i==j) for i in range(n) for j in range(n)]
    moves=[]
    for i in range(n):
        for j in range(n):
            if i!=j:
                matrix=list(root);matrix[i*n+j]=1
                moves.append((matrix,2))
    graph=GraphDefinition.matrix(n,n,moves,root)
    sizes,count,blocks=matrix_conjugate_reference(graph,1000)
    assert sizes==tuple(map(len,graph.exact_layers(1000)))
    assert sum(sizes)==168
    assert count<168 and blocks==(tuple(range(n)),)


def test_public_counts_and_samples_for_distinct_rows(tmp_path):
    from multigpubfs.api import open_session
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.root_bipartite_canonical import MatrixConjugateLayers
    n=3
    root=[int(i==j) for i in range(n) for j in range(n)]
    moves=[]
    for i in range(n):
        for j in range(n):
            if i!=j:
                matrix=list(root);matrix[i*n+j]=1
                moves.append((matrix,2))
    graph=GraphDefinition.matrix(n,n,moves,root)
    expected=graph.exact_layers(1000)
    proof=MatrixConjugateLayers.compile(graph,None,sample_limit=1000)
    direct=MatrixConjugateLayers.compile(graph,None,sample_limit=1000,witness_cache=False)
    assert proof.sizes==direct.sizes==tuple(map(len,expected))
    assert proof.operator_applications==direct.operator_applications
    for depth,layer in enumerate(expected):
        lifts=list(proof.iter_layer_states(depth))
        assert len(lifts)==len(layer)
        assert set(lifts)==set(map(tuple,layer))
    with open_session(output_root=tmp_path) as session:
        result=session.traverse(graph)
    assert result.report["backend"]=="analytic_root_matrix_conjugation"
    assert result.report["status"]=="COMPLETE"
    assert result.report["layer_sizes"]==list(map(len,expected))
    assert result.report["matrix_conjugation_representatives"]==33
    assert result.report["matrix_conjugation_group_order"]==6
    assert result.report["matrix_conjugation_operator_applications"]==198
    assert set(map(tuple,result.layer_samples[len(expected)-1]))==set(map(tuple,expected[-1]))


def test_public_rectangular_duplicate_columns_mixed_moduli_noninvertible(tmp_path):
    from multigpubfs.api import open_session
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.root_bipartite_canonical import MatrixConjugateLayers
    n,m=2,4
    root=[1,1,0,0,0,0,1,1]
    moves=[]
    for i,j in [(0,1),(1,0)]:
        matrix=[1,0,0,1]
        matrix[i*n+i]=0
        matrix[i*n+j]=-(1<<63)
        for mod in (0,2,3):
            moves.append((matrix,mod))
    graph=GraphDefinition.matrix(n,m,moves,root)
    def check(): pass
    check.remaining_seconds=lambda:30
    proof=MatrixConjugateLayers.compile(graph,check,sample_limit=1000)
    expected=graph.exact_layers(1000)
    assert proof.group_order==2
    assert proof.sizes==tuple(map(len,expected))
    for depth,layer in enumerate(expected):
        lifts=list(proof.iter_layer_states(depth))
        assert len(lifts)==len(layer)
        assert set(lifts)==set(map(tuple,layer))
    with open_session(output_root=tmp_path) as session:
        result=session.traverse(graph,max_seconds=15)
    assert result.report['backend']=='analytic_root_matrix_conjugation'
    assert result.layer_sizes==list(map(len,expected))
    assert result.report['matrix_conjugation_representatives']==9
