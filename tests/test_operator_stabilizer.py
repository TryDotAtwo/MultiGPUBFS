from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.operator_stabilizer import OperatorStabilizer
from multigpubfs.row_multiset_quotient import RowMultisetLayers, _canonical


def _check(): pass
_check.remaining_seconds = lambda: 30


def test_operator_orbits_match_exact_quotient_successors():
    n=6
    moves=[]
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix=[int(a==b) for a in range(n) for b in range(n)]
                matrix[i*n+j]=1
                moves.append((3,tuple(matrix)))
    graph=GraphDefinition.matrix(n,1,[(matrix,mod) for mod,matrix in moves],[0]*3+[1]*3)
    proof=RowMultisetLayers.compile(graph,_check)
    stabilizer=OperatorStabilizer.compile(tuple(moves),proof.blocks,"matrix",_check)
    assert stabilizer is not None
    direct, reduced = 0,0
    for layer in proof.layers:
        for rows in layer:
            labels=stabilizer.representatives(stabilizer.pattern(rows))
            state=[value for row in rows for value in row]
            def child(label):
                return _canonical(tuple((v,) for v in graph.successor(state,label)),proof.blocks)
            assert {child(i) for i in labels} == {child(i) for i in range(len(moves))}
            direct += len(moves);reduced += len(labels)
    assert reduced < direct


def test_exact_label_count_on_existing_large_binary_control():
    n=20
    moves=[]
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix=[int(a==b) for a in range(n) for b in range(n)]
                matrix[i*n+j]=1
                moves.append((2,tuple(matrix)))
    blocks=((0,),tuple(range(1,n)))
    stabilizer=OperatorStabilizer.compile(tuple(moves),blocks,"matrix",_check)
    assert stabilizer is not None
    total=0
    for b in range(2):
        for k in range(n):
            if b==k==0: continue
            rows=((b,),)+((0,),)*(n-1-k)+((1,),)*k
            total += len(stabilizer.representatives(stabilizer.pattern(rows)))
    assert total==293


def test_dispatch_cost_or_resource_refusal_preserves_direct_labels():
    from unittest.mock import patch
    from multigpubfs.operator_stabilizer import StabilizerDispatch
    from multigpubfs.structural_storage import ProofUnavailable

    moves=((1,0,2),(2,1,0),(0,2,1))
    stabilizer=OperatorStabilizer.compile(moves,((0,1,2),),"permutation",_check)
    assert stabilizer is not None
    rows=((0,),(0,),(1,))
    dispatch=StabilizerDispatch(stabilizer,_check)
    dispatch.group_rate.observe(100.0)
    dispatch.merge_rate.observe(1.0)
    dispatch.gen_rate.observe(1e-8)
    assert tuple(dispatch.choose(rows)) == tuple(range(3))
    assert dispatch.decisions["price_deferred"]==1
    dispatch=StabilizerDispatch(stabilizer,_check)
    with patch.object(stabilizer,"representatives",side_effect=ProofUnavailable("test local bound")):
        assert tuple(dispatch.choose(rows)) == tuple(range(3))
    assert dispatch.decisions["resource_deferred"]==1


def test_public_matrix_dispatch_and_direct_fallback_have_exact_equal_layers(tmp_path):
    from unittest.mock import patch
    from multigpubfs.api import open_session
    from multigpubfs.operator_stabilizer import AnchorMaps
    n=6
    moves=[]
    for i in range(n):
        for j in range(n):
            if i!=j:
                matrix=[int(a==b) for a in range(n) for b in range(n)]
                matrix[i*n+j]=1
                moves.append((matrix,3))
    graph=GraphDefinition.matrix(n,1,moves,[0]*3+[1]*3)
    expected=list(map(len,graph.exact_layers(1000)))
    with open_session(output_root=tmp_path) as session:
        result=session.traverse(graph,max_seconds=15)
    assert result.layer_sizes==expected
    assert result.report["row_multiset_operator_map_count"]>0
    assert result.report["row_multiset_operator_applications"] < result.report["row_multiset_operator_direct_equivalent"]
    with patch.object(AnchorMaps,"finish",return_value=None):
        proof=RowMultisetLayers.compile(graph,_check)
    assert list(proof.sizes)==expected
    assert proof.operator_applications==proof.operator_direct_equivalent


def test_permutation_normalizer_dispatch_exact_for_repeated_rows():
    n=6
    moves=[]
    for i in range(3):
        for j in range(3):
            if i==j:
                continue
            for k in range(3,n):
                move=list(range(n));move[i],move[j],move[k]=j,k,i;moves.append(tuple(move))
    graph=GraphDefinition.permutation([list(m) for m in moves],[0]*3+[1]*3)
    proof=RowMultisetLayers.compile(graph,_check)
    direct=RowMultisetLayers.compile(graph,_check,operator_orbits=False)
    assert proof.sizes==direct.sizes
    assert proof.operator_applications<proof.operator_direct_equivalent
    for depth in range(len(proof.sizes)):
        assert set(proof.iter_layer_states(depth))==set(direct.iter_layer_states(depth))
