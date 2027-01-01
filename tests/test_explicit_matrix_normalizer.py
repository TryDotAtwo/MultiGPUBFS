from itertools import permutations
from random import Random
from dataclasses import replace
from multigpubfs.api import open_session
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.operator_normalizer_search import MatrixNormalizerSearch
from multigpubfs.explicit_matrix_normalizer import ExplicitMatrixLayers


def test_partial_projection_matches_complete_permutation_oracle():
    rng=Random(31)
    for n in range(1,6):
        for _ in range(30):
            m=rng.randrange(1,5)
            root=tuple(rng.randrange(3) for _ in range(n*m))
            moves=tuple((rng.choice([0,2,3]),tuple(rng.randrange(-1,2) for _ in range(n*n)))
                        for _ in range(4))
            rootcols=sorted(tuple(root[i*m+j] for i in range(n)) for j in range(m))
            expected=set()
            for p in permutations(range(n)):
                if sorted(tuple(root[p[i]*m+j] for i in range(n)) for j in range(m))!=rootcols:
                    continue
                if {(mod,tuple(a[p[i]*n+p[j]] for i in range(n) for j in range(n)))
                        for mod,a in moves}==set(moves):
                    expected.add(p)
            search=MatrixNormalizerSearch(root,n,m,moves)
            assert set(search)==expected
            assert search.completed


def _directed_transvections(n):
    root=[int(i==j) for i in range(n) for j in range(n)]
    moves=[]
    for i in range(n):
        a=list(root)
        a[i*n+(i+1)%n]=1
        moves.append((a,2))
    return GraphDefinition.matrix(n,n,moves,root)


def test_nontransposition_normalizer_and_public_archive(tmp_path):
    graph=_directed_transvections(3)
    proof=ExplicitMatrixLayers.compile(graph,None,archive=True)
    expected=graph.exact_layers(1000)
    assert len(proof.group)==3 and proof.full_group
    assert proof.sizes==tuple(map(len,expected))
    assert sum(map(len,proof.layers))==58
    for method in (proof,replace(proof,lift_memo=False)):
        for depth,layer in enumerate(expected):
            rows=list(method.iter_layer_states(depth))
            assert len(rows)==len(layer)
            assert set(rows)==set(map(tuple,layer))
    with open_session(output_root=tmp_path) as session:
        result=session.traverse(graph,save_all_states=True,max_seconds=15)
    assert result.report["backend"]=="analytic_explicit_matrix_normalizer"
    assert result.report["status"]=="COMPLETE"
    assert result.layer_sizes==list(map(len,expected))
    for depth,layer in enumerate(expected):
        rows=list(result.iter_states(depth))
        assert len(rows)==len(layer)
        assert set(rows)==set(map(tuple,layer))


def test_directed_rectangular_mixed_wrap_and_duplicate_columns():
    n,m=3,6
    root=[int(i==j//2) for i in range(n) for j in range(m)]
    moves=[]
    for i in range(n):
        a=[int(j==k) for j in range(n) for k in range(n)]
        a[i*n+i]=0
        a[i*n+(i+1)%n]=-2**63
        for mod in (0,2,3):
            moves.append((a,mod))
    graph=GraphDefinition.matrix(n,m,moves,root)
    def check(): pass
    check.remaining_seconds=lambda:30
    proof=ExplicitMatrixLayers.compile(graph,check,archive=True)
    expected=graph.exact_layers(1000)
    assert len(proof.group)==3
    assert proof.sizes==tuple(map(len,expected))
    assert proof.domain==158
    assert sum(map(len,proof.layers))==54
    for depth,layer in enumerate(expected):
        rows=list(proof.iter_layer_states(depth))
        assert len(rows)==len(layer)
        assert set(rows)==set(map(tuple,layer))


def test_interrupted_group_search_uses_certified_subgroup_only(monkeypatch):
    import multigpubfs.explicit_matrix_normalizer as module
    from multigpubfs.structural_storage import ProofUnavailable

    class Interrupted:
        permutation_upper=6
        rows=3
        tested=2
        def __init__(self,*args): pass
        def __iter__(self):
            yield (0,1,2)
            yield (1,2,0)
            raise ProofUnavailable("CONTROL_LEASE")

    monkeypatch.setattr(module,"MatrixNormalizerSearch",Interrupted)
    graph=_directed_transvections(3)
    proof=ExplicitMatrixLayers.compile(graph,None)
    assert not proof.full_group and len(proof.group)==3
    assert proof.sizes==tuple(map(len,graph.exact_layers(1000)))


def test_permutation_partial_projections_match_full_oracle():
    from multigpubfs.operator_normalizer_search import PermutationNormalizerSearch
    r=Random(19)
    for n in range(2,7):
        for _ in range(20):
            root=tuple(r.randrange(n//2+1) for _ in range(n))
            moves=[]
            for k in range(4):
                move=list(range(n));r.shuffle(move);moves.append(tuple(move))
            expected=set()
            for p in permutations(range(n)):
                if any((root[i]==root[j])!=(root[p[i]]==root[p[j]]) for i in range(n) for j in range(n)):
                    continue
                inv=[0]*n
                for i,j in enumerate(p):
                    inv[j]=i
                if {tuple(inv[m[p[i]]] for i in range(n)) for m in moves}==set(moves):
                    expected.add(p)
            assert set(PermutationNormalizerSearch(root,moves))==expected


def test_permutation_nontransposition_group_with_repeated_symbols(tmp_path):
    n=6
    moves=[]
    for i in range(n):
        a=list(range(n))
        a[i],a[(i+1)%n],a[(i+2)%n]=a[(i+1)%n],a[(i+2)%n],a[i]
        moves.append(a)
    graph=GraphDefinition.permutation(moves,[9,7,3,9,7,3])
    proof=ExplicitMatrixLayers.compile(graph,None,archive=True)
    expected=graph.exact_layers(1000)
    assert proof.backend=="analytic_explicit_permutation_normalizer"
    assert len(proof.group)==6
    for d,layer in enumerate(expected):
        got=list(proof.iter_layer_states(d))
        assert len(got)==len(layer) and set(got)==set(map(tuple,layer))
    with open_session(output_root=tmp_path) as session:
        result=session.traverse(graph,save_all_states=True,max_seconds=15)
    # The inherited connected-group certificate may win here.
    assert result.bfs_completed
    assert result.layer_sizes==list(map(len,expected))
    for d,layer in enumerate(expected):
        got=list(result.iter_states(d))
        assert len(got)==len(layer) and set(got)==set(map(tuple,layer))

def test_public_permutation_normalizer_beyond_discrete_arc(tmp_path):
    n,b=9,3
    moves=[]
    for k in range(b):
        a=list(range(n))
        for i in range(b):
            a[k*b+i]=k*b+(i+1)%b
        moves.append(a)
    for i in range(n):
        for j in range(i+1,n):
            if i//b!=j//b:
                a=list(range(n));a[i],a[j]=a[j],a[i];moves.append(a)
    graph=GraphDefinition.permutation(moves,[9,7,3]*3)
    expected=graph.exact_layers(2000)
    with open_session(output_root=tmp_path) as session:
        result=session.traverse(graph,save_all_states=True,max_seconds=15)
    assert result.execution_backend=="analytic_explicit_permutation_normalizer"
    assert result.bfs_completed and result.layer_sizes==list(map(len,expected))
    assert result.report["explicit_permutation_group_order"]==18
    assert result.report["explicit_permutation_representatives"]==112
    for depth,layer in enumerate(expected):
        got=list(result.iter_states(depth))
        assert len(got)==len(layer) and set(got)==set(map(tuple,layer))


def test_permutation_search_captures_label_map_from_full_palette():
    from multigpubfs.operator_normalizer_search import PermutationNormalizerSearch
    n=6
    moves=[]
    for i in range(n):
        a=list(range(n))
        a[i],a[(i+1)%n],a[(i+2)%n]=a[(i+1)%n],a[(i+2)%n],a[i]
        moves.append(tuple(a))
    search=PermutationNormalizerSearch([9,7,3,9,7,3],moves)
    lookup={m:i for i,m in enumerate(moves)}
    for p in search:
        inv=[0]*n
        for i,j in enumerate(p):
            inv[j]=i
        expected=tuple(lookup[tuple(inv[m[p[i]]] for i in range(n))] for m in moves)
        assert search.last_operator_map==expected
