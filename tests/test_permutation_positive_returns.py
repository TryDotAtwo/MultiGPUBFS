from itertools import permutations
from random import Random
from collections import deque
from math import factorial
from time import monotonic
import pytest

from multigpubfs.rolling_graded_permutation import RollingGradedPermutation,inverse_order
from multigpubfs.positive_map_words import positive_inverse_words
from multigpubfs import GraphDefinition,_topspin
from test_graded_permutation import sign,swap


def compose(a,b):
    # Physical action on source positions; apply b then a.
    return tuple(b[i] for i in a)


def test_generic_map_search_for_odd_permutation_words():
    rng=Random(629157);controls=0
    for n in range(4,7):
        odd=[p for p in permutations(range(n)) if sign(p)]
        for _ in range(40):
            labels=tuple(rng.sample(odd,rng.randrange(1,5)))
            inv=tuple(inverse_order(a)[0] for a in labels)
            cap=2*rng.randrange(1,4)-1;identity=tuple(range(n))
            seen={identity:0};todo=deque([identity])
            while todo:
                a=todo.popleft()
                if seen[a]==cap:continue
                for b in labels:
                    v=compose(b,a)
                    if v not in seen:seen[v]=seen[a]+1;todo.append(v)
            words=positive_inverse_words(identity,labels,inv,2,cap,compose,lambda a:a,lambda:None)
            assert bool(words)==all(x in seen for x in inv)
            if words:
                for j,word in enumerate(words):
                    a=identity
                    for k in word:a=compose(labels[k],a)
                    assert a==inv[j] and len(word)<=cap and len(word)%2
            controls+=1
    assert controls==120


def _graph(n):
    # Full symmetry is proved independently by adjacent transpositions;
    # the added odd actions form a positive relation of length four.
    a=tuple(list(range(1,6))+[0]+list(range(6,n)))
    b=tuple(swap(n,0,1));c=tuple(swap(n,1,2))
    d=inverse_order(compose(c,compose(b,a)))[0]
    moves=[swap(n,j,j+1) for j in range(n-1)]+[list(a),list(d)]
    return GraphDefinition.permutation(moves,list(range(n)))


def test_capacity_admission_with_shorter_words_and_native_abi():
    graph=_graph(15);old=RollingGradedPermutation.compile(graph)
    assert old.full_domain and old.history==3 and old.slots==16 and old.domain==factorial(15)
    inv=[dict(free_bytes=280<<30)]
    cap=dict(rolling_graded_permutation_pull_v1=True)
    assert _topspin.rolling_graded_permutation_capacity_request(graph,None,cap,{},[0],
        inv,reachable=None,deadline=monotonic()+10) is None
    cap.update(rolling_graded_permutation_word_v1=True,rolling_graded_permutation_word_push_metadata_bytes=32)
    req=_topspin.rolling_graded_permutation_capacity_request(graph,None,cap,{},[0],
        inv,reachable=None,deadline=monotonic()+10)
    assert req and req["rolling_history"]==2 and req["rolling_slots"]==20
    assert req["rank_domain"]==factorial(15) and req["rotation_full_domain"]
    assert req["graded_push_core"]==[15*len(old.moves)]
    assert req["graded_plan"]["guarded_bytes"][0]<=280<<30
    finite=_topspin.rolling_graded_permutation_capacity_request(graph,10,cap,{},[0],inv,
        reachable=None,deadline=monotonic()+10)
    assert finite and finite["rolling_history"]==2 and "graded_push_core" not in finite
    assert _topspin.rolling_graded_permutation_capacity_request(graph,None,cap,{},[0],
        inv,reachable=None,deadline=monotonic()-1) is None
    from types import SimpleNamespace
    from multigpubfs.graded_permutation_native import native_call
    oldlib=SimpleNamespace(mgbfs_rolling_graded_permutation_pull_v1=lambda:1,
        mgbfs_rolling_graded_permutation_traverse_v1=lambda *a:pytest.fail("cannot use old proof for smaller arena"))
    assert native_call(dict(req,devices=[0]),oldlib,_topspin._Result,_topspin._Cancel,8,32)["unavailable"]=="POSITIVE_RETURN_WORD_ABI_UNAVAILABLE"
    import os,ctypes as ct
    from pathlib import Path
    path=Path(os.environ.get("MGBFS_CUDA_LIB_DIR",""))/"libmgbfs_cuda.so"
    if not path.is_file():return
    lib=ct.CDLL(str(path))
    if not hasattr(lib,"mgbfs_rolling_graded_permutation_word_v1"):return
    assert lib.mgbfs_rolling_graded_permutation_word_v1()==1
    assert lib.mgbfs_rolling_graded_permutation_word_push_v1()==32
    req.update(library=str(path),devices=[2**32-1])
    with pytest.raises(RuntimeError,match="cudaGetDevice|invalid graded pull device"):
        _topspin._native_call(req)
    with pytest.raises(RuntimeError,match="cudaGetDevice|invalid graded pull device"):
        _topspin._native_call(dict(finite,library=str(path),devices=[2**32-1]))
    with pytest.raises(RuntimeError,match="positive return witness"):
        _topspin._native_call(dict(req,permutation_word_witnesses=req["permutation_word_witnesses"][:-1]))
    bad=list(req["permutation_word_witnesses"]);bad[1]=len(req["rotation_moves"])
    with pytest.raises(RuntimeError,match="positive return witness"):
        _topspin._native_call(dict(req,permutation_word_witnesses=bad))


def test_small_independent_bfs_under_positive_return_radius():
    from multigpubfs.rolling_graded_permutation import rolling_reference
    graph=_graph(6);p=RollingGradedPermutation.compile(graph);q=p.shorten_to_capacity(2,lambda:None)
    assert q and q.history==2
    vertices=list(permutations(range(6)));index={v:i for i,v in enumerate(vertices)}
    nb=[[index[tuple(v[i] for i in row)] for row in q.moves] for v in vertices]
    expected=graph.exact_layers(720)
    out=rolling_reference(nb,[sign(v) for v in vertices],0,2,q.radius)
    assert out==[{index[tuple(v)] for v in layer} for layer in expected]
