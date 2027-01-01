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
