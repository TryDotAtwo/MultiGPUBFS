from itertools import product
from random import Random
from collections import deque
from time import monotonic
import pytest

from multigpubfs.rooted_cyclic_grade import compile_grade,compile_short_returns,compile_rolling_returns,_matrix
from multigpubfs.affine_positive_returns import inverse_on_box,compile_positive_returns


def apply(q,mat,z):
    n=len(z);w=n+1
    return tuple(sum(mat[i*w+j]*v for j,v in enumerate((*z,1)))%q for i in range(n))


def test_inverse_solver_on_actual_composite_ideal_boxes():
    rng=Random(92184);count=0
    for q in range(2,14):
        for _ in range(70):
            ds=tuple(rng.choice([d for d in range(1,q+1) if q%d==0]) for _ in range(2))
            a=tuple(rng.choice([a for a in range(q) if a*ds[j]%ds[i]==0]) if j<2
                else rng.randrange(q//ds[i])*ds[i] for i in range(2) for j in range(3))+(0,0,1)
            vertices=list(product(*(range(0,q,d) for d in ds)))
            inv=inverse_on_box(q,ds,a)
            assert bool(inv)==(len({apply(q,a,z) for z in vertices})==len(vertices))
            if inv:
                assert all(apply(q,inv,apply(q,a,z))==apply(q,a,apply(q,inv,z))==z for z in vertices)
            count+=1
    assert count==840


def test_positive_word_search_matches_explicit_action_group_oracle():
    rng=Random(7603);controls=0
    for q in range(3,10):
        for _ in range(30):
            # Positive affine actions with fixed grade increment; second
            # coordinate may be any invertible affine row.
            from math import gcd
            labels=[]
            for _ in range(rng.randrange(1,4)):
                a=rng.choice([a for a in range(q) if gcd(a,q)==1])
                labels.append(((0,1,()),(1,rng.randrange(q),tuple((i,v) for i,v in
                    ((0,rng.randrange(q)),(1,(a-1)%q)) if v))))
            ds=(1,1);grade=compile_grade(q,ds,labels)
            assert grade
            vertices=list(product(range(q),repeat=2));idx={x:i for i,x in enumerate(vertices)}
            maps=[tuple(idx[apply(q,_matrix(q,2,labels[j]),z)] for z in vertices) for j in grade.labels]
            ident=tuple(range(len(vertices)));limit=rng.randrange(1,4)
            goals=[]
            for a in maps:
                inv=[0]*len(a)
                for i,j in enumerate(a):inv[j]=i
                goals.append(tuple(inv))
            # Explicit independent group-map BFS, bounded by the exact
            # requested history. This is a small oracle, not production.
            distances={ident:0};todo=deque([ident]);cap=limit*grade.period-1
            while todo:
                a=todo.popleft()
                if distances[a]==cap:continue
                for b in maps:
                    w=tuple(b[i] for i in a)
                    if w not in distances:distances[w]=distances[a]+1;todo.append(w)
            cert=compile_positive_returns(grade,labels,limit)
            assert bool(cert)==all(t in distances for t in goals)
            if cert:
                assert cert.history<=limit
                for k,(tag,word) in enumerate(cert.witnesses):
                    assert tag=="word" and 0<len(word)<=cap
                    a=ident
                    for j in word:a=tuple(maps[grade.labels.index(j)][i] for i in a)
                    assert a==goals[k]
            controls+=1
    assert controls==210


def _product_graph(q,b,translations):
    from multigpubfs import GraphDefinition
    n=2*b+1;rows=[]
    for i in range(b):
        for j in translations:
            a=[[int(k==l) for l in range(n)] for k in range(n)]
            a[2*i][-1]=q//(3 if q==6 else 2);a[2*i+1][-1]=j
            rows.append(([v for row in a for v in row],q))
    return GraphDefinition.matrix(n,1,rows,[0]*(n-1)+[1])


@pytest.mark.parametrize("q,translations,bytes_,history,domain",[
    (6,(1,2,3),1536<<20,1,18**8),
    (10,(1,4),5632<<20,2,20**8),
])
def test_capacity_rescue_and_native_word_stream(q,translations,bytes_,history,domain):
    from multigpubfs import _topspin
    import ctypes as ct,os
    from pathlib import Path
    graph=_product_graph(q,8,translations)
    # A genuinely complete product orbit, not merely the ideal-box
    # cardinality. Independently verify the local orbit first.
    dx=q//(3 if q==6 else 2);seen={(0,0)};todo=[(0,0)]
    for x,y in todo:
        for dy in translations:
            v=((x+dx)%q,(y+dy)%q)
            if v not in seen:seen.add(v);todo.append(v)
    assert len(seen)**8==domain
    caps=dict(rolling_graded_affine_pull_v1=True)
    inv=[dict(free_bytes=bytes_)]
    old=_topspin.graded_affine_capacity_request(graph,None,caps,{},[0],inv,deadline=monotonic()+10)
    assert old is None
    caps.update(rolling_graded_affine_word_v1=True,rolling_graded_affine_word_push_metadata_bytes=32)
    req=_topspin.graded_affine_capacity_request(graph,None,caps,{},[0],inv,deadline=monotonic()+10)
    assert req and req["affine_word_witnesses"] and req["rank_domain"]==domain and req["rolling_history"]==history
    assert req["graded_plan"]["guarded_bytes"][0]<=bytes_
    assert ("graded_push_core" in req)==(history>1)
    path=Path(os.environ.get("MGBFS_CUDA_LIB_DIR",""))/"libmgbfs_cuda.so"
    if not path.is_file():return
    lib=ct.CDLL(str(path))
    if not hasattr(lib,"mgbfs_rolling_graded_affine_word_v1"):return
    assert lib.mgbfs_rolling_graded_affine_word_v1()==1
    assert lib.mgbfs_rolling_graded_affine_word_push_v1()==32
    req.update(library=str(path),devices=[2**32-1])
    with pytest.raises(RuntimeError,match="cudaGetDevice|invalid graded pull device"):
        _topspin._native_call(req)
    with pytest.raises(RuntimeError,match="positive return witness"):
        _topspin._native_call(dict(req,affine_witnesses=req["affine_witnesses"][:-1]))
    bad=list(req["affine_witnesses"]);bad[1]=len(req["rotation_moves"])
    with pytest.raises(RuntimeError,match="positive return witness"):
        _topspin._native_call(dict(req,affine_witnesses=bad))
