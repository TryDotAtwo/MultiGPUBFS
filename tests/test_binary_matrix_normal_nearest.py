from collections import deque
from random import Random

from multigpubfs import GraphDefinition
from multigpubfs.binary_affine_normal_nearest import _apply,_inverse,compile_binary_normal_nearest
from multigpubfs.binary_affine_order import binary_map_order_multiple,single_matrix_shared_bound
from multigpubfs.binary_matrix_hull import compile_binary_matrix_hull


def _invertible(n,rng,steps):
    cols=[1<<j for j in range(n)]
    for _ in range(steps):
        a,b=rng.sample(range(n),2);cols[a]^=cols[b]
    return tuple(cols)


def _power(cols,k):
    out=tuple(1<<j for j in range(len(cols)))
    while k:
        if k&1:out=tuple(_apply(cols,v) for v in out)
        cols=tuple(_apply(cols,v) for v in cols);k>>=1
    return out


def _graph(cols,biases,rng,*,physical_extra=1,physical_cols=2):
    r=len(cols[0]);n=r+1+physical_extra
    identity=tuple(1<<j for j in range(n));C=_invertible(n,rng,3*n)
    Ci=_inverse(C,lambda:None);mats=[]
    for A,b in zip(cols,biases):
        H=(*A,b|1<<r,*([0]*physical_extra))
        # Extra physical directions may be singular; the rooted hull is
        # unaffected. Obscure the constant direction by similarity.
        physical=tuple(_apply(C,_apply(H,v)) for v in Ci)
        flat=[(physical[j]>>i)&1 for i in range(n) for j in range(n)]
        mats.append((flat,2))
    root=_apply(C,1<<r)
    initial=[((root>>i)&1) if c%2==0 else 0 for i in range(n) for c in range(physical_cols)]
    return GraphDefinition.matrix(n,physical_cols,mats,initial)


def test_binary_order_multiple_independent():
    rng=Random(518)
    for n in range(2,9):
        for _ in range(30):
            A=_invertible(n,rng,5*n)
            I=tuple(1<<j for j in range(n));actual=1;current=A
            while current!=I:
                current=tuple(_apply(A,v) for v in current);actual+=1
            multiple=binary_map_order_multiple(A,lambda:None)
            assert multiple%actual==0 and _power(A,multiple)==I
    assert binary_map_order_multiple((1,0),lambda:None) is None
    # A nontrivial companion with degree too large for orbit enumeration.
    n=37
    A=tuple(1<<(j+1) for j in range(n-1))+(3,)
    multiple=binary_map_order_multiple(A,lambda:None)
    assert _power(A,multiple)==tuple(1<<j for j in range(n))


def test_rooted_binary_matrix_hull_random_mixed_affine():
    rng=Random(909)
    for _ in range(80):
        r=rng.randrange(2,6);I=tuple(1<<j for j in range(r))
        labels=[I]*r;biases=[1<<j for j in range(r)]
        for j in range(rng.randrange(1,4)):
            A=_invertible(r,rng,r)
            if A==I:A=tuple(v^(2 if i==0 else 0) for i,v in enumerate(A))
            labels.append(A);biases.append(rng.randrange(1<<r))
        graph=_graph(labels,biases,rng)
        hull=compile_binary_matrix_hull(graph,lambda:None)
        assert hull is not None and hull.bits==r and hull.translation_rank==r
        root=tuple(graph.start);queue=deque([root]);dist={root:0}
        for x in list(queue):assert hull.decode(hull.encode(x))==list(x)
        while queue:
            x=queue.popleft();row=hull.encode(x);z=sum(v<<j for j,v in enumerate(row[:-1]))
            for label in range(graph.generator_count):
                y=tuple(graph.successor(list(x),label));mask=_apply(hull.columns[label],z)^hull.biases[label]
                assert hull.decode([(mask>>j)&1 for j in range(r)]+[1])==list(y)
                if y not in dist:dist[y]=dist[x]+1;queue.append(y)
        assert len(dist)==1<<r
        targets=list(enumerate(rng.sample(list(dist),4)))
        plan=compile_binary_normal_nearest(hull,targets,lambda:None)
        assert plan is not None
        best=min((dist[x],i,x) for i,x in targets)
        assert plan.result[:3]==best
        state=graph.start
        for g in plan.result[3]:state=graph.successor(state,g)
        assert tuple(state)==best[2]


def test_large_hidden_matrix_hull_public_nearest(tmp_path):
    from multigpubfs import open_session
    r=30;I=tuple(1<<j for j in range(r));A=list(I);A[0]=2;A[1]=3
    graph=_graph([I]*r+[tuple(A)],[1<<j for j in range(r)]+[1],Random(4),physical_extra=1)
    hull=compile_binary_matrix_hull(graph,lambda:None)
    assert hull.bits==r and hull.lower_bound==1<<r
    assert single_matrix_shared_bound(hull,lambda:None)==6
    target=hull.decode([1]*r+[1])
    direct=compile_binary_normal_nearest(hull,[(0,tuple(target))],lambda:None)
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.solve(graph,targets=[target],max_seconds=30)
    assert result.report["status"]=="COMPLETE"
    assert result.report["d_min"]==direct.result[0]
    assert result.report["binary_matrix_hull"]["rank"]==30


def test_rooted_restriction_not_ambient_invertibility():
    r=4;I=tuple(1<<j for j in range(r))
    A=(2,1,4,8)
    g=_graph([I, A],[1,0],Random(30),physical_extra=2,physical_cols=3)
    h=compile_binary_matrix_hull(g,lambda:None)
    assert h.bits==2 and h.lower_bound==4
    import pytest
    with pytest.raises(ValueError):h.encode([0]*g.state_elements)
    # Noninvertible on the admitted displacement space, not just an
    # unused ambient direction; the normal form must decline.
    g=_graph([I]*r+[(0,2,4,8)],[1<<j for j in range(r)]+[0],Random(31))
    assert compile_binary_matrix_hull(g,lambda:None) is None
    # A repeated irreducible factor (x+1)^5 needs the 2^3 part.
    J=tuple((1<<j)|((1<<(j-1)) if j else 0) for j in range(5))
    assert binary_map_order_multiple(J,lambda:None)==8
