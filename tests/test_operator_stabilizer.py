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
