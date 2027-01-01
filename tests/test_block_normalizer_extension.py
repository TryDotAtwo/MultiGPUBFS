from itertools import product,permutations
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.row_multiset_quotient import RowMultisetLayers,_matrix_blocks,_canonical
from multigpubfs.block_normalizer_extension import discover_block_cosets


def _coupled_matrix(b):
    n=2*b
    root=[1]*n
    moves=[]
    for i in range(n):
        for j in range(n):
            if i==j:
                continue
            if i//b==j//b:
                a=[int(x==y) for x in range(n) for y in range(n)]
                a[i*n+j]=1
                moves.append((a,2))
            elif i<j:
                a=[int(x==y) for x in range(n) for y in range(n)]
                a[i*n+j]=a[j*n+i]=1
                moves.append((a,2))
    return GraphDefinition.matrix(n,1,moves,root)


def test_block_cosets_cover_exact_group_without_internal_permutations():
    graph=_coupled_matrix(3)
    action=graph.action
    root=tuple((v,) for v in graph.start)
    moves=tuple((g["modulo"],tuple(g["matrix"])) for g in action["generators"])
    blocks,_=_matrix_blocks(root,moves,6,lambda:None,capture=False)
    cosets=discover_block_cosets(root,blocks,moves,"matrix",None)
    assert cosets.order==2 and cosets.tested==4 and cosets.full
    explicit=[]
    for p in permutations(range(6)):
        if {(mod,tuple(a[p[i]*6+p[j]] for i in range(6) for j in range(6))) for mod,a in moves}==set(moves):
            explicit.append(p)
    assert len(explicit)==72
    for state in product((0,1),repeat=6):
        rows=tuple((v,) for v in state)
        expected={tuple(state[i] for i in p) for p in explicit}
        key,factor=cosets.canonical(_canonical(rows,blocks))
        got=list(cosets.lifts(key))
        assert len(got)==len(expected) and set(got)==expected
        expected_key=min(_canonical(tuple((state[i],) for i in p),blocks) for p in explicit)
        assert key==expected_key
    assert cosets.ambient_upper(2,10)==10
    assert cosets.ambient_upper(2,9)==10


def test_compact_ambient_capacity_switch_and_complete_layer_lifts():
    graph=_coupled_matrix(3)
    expected=graph.exact_layers(1000)
    # Exact ambient K bound=16, quotient bound=10. This is a
    # synthetic capacity contract, not the production selector threshold.
    proof=RowMultisetLayers.compile(graph,None,limit=10,reachable_lower=64)
    assert proof.coset_active_from==0
    assert proof.coset_receipt["decision"]=="capacity"
    assert sum(map(len,proof.layers))==10
    assert proof.sizes==tuple(map(len,expected))
    for depth,layer in enumerate(expected):
        found=list(proof.iter_layer_states(depth))
        assert len(found)==len(layer) and set(found)==set(map(tuple,layer))


def test_block_cosets_compensating_columns_with_exact_archive_lifts():
    graph=_coupled_matrix(2)
    moves=[(g["matrix"],g["modulo"]) for g in graph.action["generators"]]
    graph=GraphDefinition.matrix(4,2,moves,[1,0]*2+[0,1]*2)
    expected=graph.exact_layers(1000)
    proof=RowMultisetLayers.compile(graph,None,limit=55)
    assert proof.coset_active_from==0
    assert proof.block_cosets.order==2
    assert (1,0) in [q for _,q in proof.block_cosets.maps]
    assert proof.sizes==tuple(map(len,expected))
    for depth,layer in enumerate(expected):
        found=list(proof.iter_layer_states(depth))
        assert len(found)==len(layer) and set(found)==set(map(tuple,layer))
