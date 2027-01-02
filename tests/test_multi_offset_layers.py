from time import perf_counter
from collections import Counter
from itertools import product
from math import inf
from multigpubfs import GraphDefinition,open_session
from multigpubfs.cross_orbit_layers import compile_cross_orbit_layers
from multigpubfs.multi_quotient_layers import compile_multi_quotient
from multigpubfs.structural_storage import ProofStorage
from test_cross_orbit_layers import _oracle,_compare
from test_multi_quotient_path import _overlap_actions


def _expected(n,rows,moves):
    # Independent group-coordinate convolution for S3 x C3 with
    # common phase; local shortest distances from the actual map.
    root=(0,);d={root:0};todo=[root]
    for x in todo:
        for move in moves[:2]:
            child=(move[0][x[0]],)
            if child not in d:d[child]=d[x]+1;todo.append(child)
    # Retain all private-coordinate distance vectors for small n.
    # For large n aggregate equal vectors and their multiplicities.
    profiles=Counter(tuple(d[(3*i+c,)] for c in range(3)) for i in range(6))
    dp={(0,inf,inf):1}
    for _ in range(n):
        out=Counter()
        for p,a in dp.items():
            for q,b in profiles.items():
                r=tuple(min(p[i]+q[(c-i)%3] for i in range(3)) for c in range(3))
                out[r]+=a*b
        dp=out
    hist=Counter()
    for p,m in dp.items():
        for d in p:hist[d]+=m
    return tuple(hist.get(i,0) for i in range(max(hist)+1))


def test_many_overlapping_components_exact_layers_and_archive(tmp_path,monkeypatch):
    n=4;rows,moves=_overlap_actions(n)
    p=compile_cross_orbit_layers(rows,moves,ProofStorage(None),exact_local_orbits=True)
    assert p is not None and p.cross_orbit["method"]=="local_quotient_offset_profiles"
    ref=_oracle(moves,tuple(map(len,rows)))
    from multigpubfs import multi_offset_layers as module
    calls=0;apply=module._apply
    def counted(move,state):
        nonlocal calls
        calls+=1;return apply(move,state)
    with monkeypatch.context() as patch:
        patch.setattr(module,"_apply",counted)
        _compare(p,ref)
    assert calls*len(rows)==p.cross_orbit["full_archive_replay_map_reads"]
    assert p.layer_sizes()==_expected(n,rows,moves)
    print(p.cross_orbit)
    w=len(rows[0])
    graph=GraphDefinition.permutation([[f*w+v for f,m in enumerate(move) for v in m]
                                       for move in moves],list(range(n*w)))
    ref=graph.exact_layers(3*6**n)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(graph,save_all_states=True)
    assert r.report["coupled_permutation_cross_orbit"]["method"]=="local_quotient_offset_profiles"
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))


def test_public_many_overlapping_components_full_bfs(tmp_path):
    n=18;rows,moves=_overlap_actions(n);w=len(rows[0])
    graph=GraphDefinition.permutation([[f*w+v for f,m in enumerate(move) for v in m]
                                       for move in moves],list(range(n*w)))
    expected=_expected(n,rows,moves)
    start=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(graph)
    assert r.execution_backend=="analytic_coupled_permutation"
    f=r.report["coupled_permutation_cross_orbit"]
    assert f["method"]=="local_quotient_offset_profiles"
    assert r.layer_sizes==list(expected) and sum(expected)==3*6**n
    print("public offset profiles",sum(expected),"vertices",perf_counter()-start,f)


def test_nonabelian_pairwise_overlap_chain():
    from itertools import permutations
    S=tuple(permutations(range(3)));x=(1,0,2);y=(0,2,1)
    sid={s:i for i,s in enumerate(S)}
    def mul(a,b):return tuple(a[j] for j in b)
    sizes=(11,11,11,6,6)
    rows=[tuple((i,) for i in range(n)) for n in sizes]
    identity=tuple(tuple(range(n)) for n in sizes)
    moves=[];groups=[]
    for owner in range(3):
        start=len(moves)
        local=list(identity)
        local[owner]=tuple((i+1)%sizes[owner] for i in range(sizes[owner]))
        moves.append(tuple(local))
        if owner<2:
            for a in (x,y):
                local=list(identity);local[3+owner]=tuple(sid[mul(a,b)] for b in S)
                moves.append(tuple(local))
        if owner>0:
            for a in (x,y):
                local=list(identity);local[3+owner-1]=tuple(sid[mul(b,a)] for b in S)
                moves.append(tuple(local))
        groups.append(tuple(range(start,len(moves))))
    # Supply the exact independently verified cross-commuting groups
    # to test the general theorem, not a dispatch heuristic.
    for i,A in enumerate(groups):
        for B in groups[i+1:]:
            for a in A:
                for b in B:
                    for p,q in zip(moves[a],moves[b]):
                        assert all(p[q[x]]==q[p[x]] for x in range(len(p)))
    p,_=compile_multi_quotient(rows,tuple(moves),tuple(groups),ProofStorage(None),0,
                               lambda:((True,)*len(moves),0))
    assert p is not None and p.cross_orbit["method"]=="local_quotient_offset_profiles"
    ref=_oracle(moves,sizes)
    assert p.domain==11**3*36
    _compare(p,ref)
    print("nonabelian chain",p.cross_orbit)
