from collections import deque
from random import Random
from itertools import product
from math import prod

from multigpubfs import GraphDefinition
from multigpubfs.modular_affine_chart import compile_modular_affine_chart,apply,add
from multigpubfs.modular_translation_metric import compile_modular_translation_metric
from multigpubfs.modular_affine_normal_nearest import compile_modular_normal_nearest,modular_shared_group_bound


def graph_affine(q,div,shared,*,extra=1):
    r=len(div);n=r+1+extra;I=tuple(tuple(int(i==j) for j in range(r)) for i in range(r))
    labels=[(I,tuple(d if i==j else 0 for i in range(r))) for j,d in enumerate(div)]+shared
    matrices=[]
    for A,b in labels:
        flat=[]
        for i in range(r):flat.extend([*A[i],b[i],*([0]*extra)])
        flat.extend([0]*r+[1]+[0]*extra)
        for _ in range(extra):flat.extend([0]*n)
        matrices.append((flat,q))
    return GraphDefinition.matrix(n,1,matrices,[0]*r+[1]+[0]*extra)


def test_directed_modular_metric_exact():
    rng=Random(166)
    for _ in range(40):
        q=rng.choice([4,6,8,9]);r=2
        vectors=tuple(sorted(set(tuple(rng.randrange(q) for _ in range(r)) for __ in range(rng.randrange(1,5)))))
        if not any(any(v) for v in vectors):continue
        metric=compile_modular_translation_metric(vectors,q,lambda:None);assert metric is not None
        root=(0,)*r;dist={root:0};pending=deque([root])
        while pending:
            x=pending.popleft()
            for v in vectors:
                y=add(x,v,q)
                if y not in dist:dist[y]=dist[x]+1;pending.append(y)
        for x in product(range(q),repeat=r):
            found=metric.query(x,lambda:None)
            if x not in dist:assert found is None
            else:
                assert found[0]==dist[x]
                result=root;word=tuple(metric.word(found[1],lambda:None))
                for label in word:result=add(result,vectors[label],q)
                assert result==x and len(word)==dist[x]


def test_modular_chart_and_normal_nearest_random_nonunit_ideals():
    rng=Random(785)
    for _ in range(45):
        q=rng.choice([4,6,8,9,12]);r=rng.choice([2,3])
        d=rng.choice([i for i in range(1,q) if q%i==0]);div=[d,d]+([1] if r==3 else [])
        I=[[int(i==j) for j in range(r)] for i in range(r)]
        A=[row.copy() for row in I];A[0][1]=1
        b=tuple(d*rng.randrange(q//d)%q if i<2 else rng.randrange(q) for i in range(r))
        graph=graph_affine(q,div,[(tuple(map(tuple,A)),b)])
        chart=compile_modular_affine_chart(graph,lambda:None);assert chart is not None
        assert chart.divisors==tuple(div)
        root=tuple(graph.start);dist={root:0};pending=deque([root])
        while pending:
            x=pending.popleft();z=chart.encode(x)
            for label,(cols,bias) in enumerate(zip(chart.columns,chart.biases)):
                y=tuple(graph.successor(list(x),label));raw=add(apply(cols,z,chart.divisors,q),bias,q)
                assert chart.decode(raw)==list(y)
                if y not in dist:dist[y]=dist[x]+1;pending.append(y)
        assert len(dist)==prod(q//v for v in div)
        targets=list(enumerate(rng.sample(list(dist),min(3,len(dist)))))
        proof=compile_modular_normal_nearest(chart,targets,lambda:None)
        assert proof is not None
        best=min((dist[v],i,v) for i,v in targets)
        assert proof.result[:3]==best
        x=graph.start
        for label in proof.result[3]:x=graph.successor(x,label)
        assert tuple(x)==best[2]


def test_large_modular_normal_public(tmp_path):
    from multigpubfs import open_session
    q=12;r=16;div=[2,2]+[1]*(r-2);A=[[int(i==j) for j in range(r)] for i in range(r)];A[0][1]=1
    graph=graph_affine(q,div,[(tuple(map(tuple,A)),(2,)+(0,)*(r-1))])
    chart=compile_modular_affine_chart(graph,lambda:None)
    bound=modular_shared_group_bound(chart,lambda:None)
    assert bound is not None and bound["macro_upper"]<chart.lower_bound
    target=graph.successor(graph.successor(graph.start,r-2),r-1)
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.solve(graph,targets=[target],max_seconds=30)
    assert result.report["status"]=="COMPLETE" and result.report["d_min"]==2
    assert result.report["backend"]=="analytic_modular_affine_normal_nearest"
    # Independent two-coordinate control and all other literal axes.
    far=chart.decode(tuple(q-d for d in div))
    local={(0,0):0};queue=deque([(0,0)])
    while queue:
        x,y=queue.popleft()
        for z in (((x+2)%q,y),(x,(y+2)%q),((x+y+2)%q,y)):
            if z not in local:local[z]=local[x,y]+1;queue.append(z)
    expected=local[(q-2,q-2)]+(r-2)*(q-1)
    with open_session(gpus=1,output_root=tmp_path/"far") as session:
        result=session.solve(graph,targets=[far],max_seconds=30)
    assert result.report["backend"]=="analytic_modular_affine_normal_nearest"
    assert result.report["d_min"]==expected==160


def test_mixed_ideal_restriction_and_hidden_module():
    from multigpubfs.modular_affine_chart import sub
    q=12;div=(2,4,3);I=[[int(i==j) for j in range(3)] for i in range(3)]
    A=[row.copy() for row in I];A[0][1]=1
    B=[row.copy() for row in I];B[1][0]=2
    graph=graph_affine(q,div,[(tuple(map(tuple,A)),(2,0,0)),(tuple(map(tuple,B)),(0,4,3))])
    chart=compile_modular_affine_chart(graph,lambda:None)
    assert chart is not None and chart.divisors==div
    states=list(product(*[range(0,q,d) for d in div]))
    for z in states:
        for cols,b,inv in zip(chart.columns,chart.biases,chart.inverses):
            y=add(apply(cols,z,div,q),b,q)
            assert apply(inv,sub(y,b,q),div,q)==z
    # Similarity mixes the homogeneous coordinate with a varying
    # direction; the independent ideal box alone is insufficient.
    q=6;r=2;A=((1,1),(0,1));g=graph_affine(q,(1,1),[(A,(0,0))],extra=0)
    data=g.to_dict();n=3
    C=[[int(i==j) for j in range(n)] for i in range(n)];C[2][0]=1
    Ci=[[int(i==j) for j in range(n)] for i in range(n)];Ci[2][0]=-1
    def mm(X,Y):
        return [[sum(X[i][k]*Y[k][j] for k in range(n))%q for j in range(n)] for i in range(n)]
    matrices=[]
    for row in data["action"]["generators"]:
        M=[row["matrix"][i*n:(i+1)*n] for i in range(n)]
        matrices.append(([v for line in mm(mm(C,M),Ci) for v in line],q))
    hidden=GraphDefinition.matrix(n,1,matrices,[0,0,1])
    h=compile_modular_affine_chart(hidden,lambda:None)
    assert h is not None and "rooted_module_projection" in h.evidence()
    target=hidden.successor(hidden.successor(hidden.start,0),1)
    result=compile_modular_normal_nearest(h,[(0,tuple(target))],lambda:None)
    assert result is not None and result.result[0]==2
