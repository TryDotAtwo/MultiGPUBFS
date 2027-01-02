from itertools import product
from math import comb
from time import perf_counter
from multigpubfs import GraphDefinition,open_session
from multigpubfs.cross_orbit_layers import compile_cross_orbit_layers
from multigpubfs.structural_storage import ProofStorage
from test_cross_orbit_layers import _oracle,_compare


def _shared_resets(n):
    # Private bit flip and shared irreversible reset. Every original
    # label acts on every physical factor, no private physical block.
    rows=[tuple(product(range(2),repeat=2))]*n
    ids={s:i for i,s in enumerate(rows[0])}
    moves=tuple(tuple(tuple(ids[(x^(f==g),1)] for x,_ in rows[f])
                      for f in range(n)) for g in range(n))
    return rows,moves


def _expected(n):
    # One state for each private subset after a reset, plus the
    # original root. The all-zero subset needs two positive flips.
    h=[comb(n,d) for d in range(n+1)]
    h[2]+=1
    return tuple(h)


def test_irreversible_all_collided_exact_layers():
    n=10;rows,moves=_shared_resets(n)
    physical=[tuple((i,) for i in range(4))]*n
    p=compile_cross_orbit_layers(physical,moves,ProofStorage(None),exact_local_orbits=True)
    assert p is not None and p.cross_orbit["method"]=="local_quotient_future_profiles"
    assert p.layer_sizes()==_expected(n)
    ref=_oracle(moves,tuple(map(len,rows)))
    _compare(p,ref)
    print("irreversible shared profiles",p.cross_orbit)


def test_public_irreversible_collided_large(tmp_path):
    n=20;rows,moves=_shared_resets(n);w=4;size=w*n
    matrices=[]
    for move in moves:
        M=[0]*(size*size)
        for f,m in enumerate(move):
            for i,j in enumerate(m):M[(f*w+j)*size+f*w+i]=1
        matrices.append((M,2))
    g=GraphDefinition.matrix(size,1,matrices,[1,0,0,0]*n)
    start=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_matrix"
    facts=r.report["coupled_matrix_group_cross_orbit"][0]
    assert facts["method"]=="local_quotient_future_profiles"
    assert r.layer_sizes==list(_expected(n)) and sum(r.layer_sizes)==2**n+1
    attempts=r.report["session_policy"]["structural_selection_attempts"]
    radix=next(x for x in attempts if x["stage"]=="matrix_radix")
    assert radix["outcome"]=="DEFERRED"
    assert not any(x["stage"]=="matrix_radix_hidden_clock" for x in attempts)
    print("public future profiles",sum(r.layer_sizes),perf_counter()-start,facts,attempts)


def test_noncommuting_local_groups_different_shared_resets():
    from itertools import permutations
    S=tuple(permutations(range(3)));x=(1,0,2);y=(0,2,1)
    def mul(a,b):return tuple(a[j] for j in b)
    n=5
    local=tuple(product(S,range(3)));ids={s:i for i,s in enumerate(local)}
    moves=[]
    for owner in range(n):
        for j,a in enumerate((x,y)):
            cap=1+(owner+j)%2
            moves.append(tuple(tuple(ids[(mul(a,b) if owner==f else b,max(c,cap))]
                                     for b,c in local) for f in range(n)))
    rows=[tuple((i,) for i in range(len(local)))]*n
    p=compile_cross_orbit_layers(rows,tuple(moves),ProofStorage(None),exact_local_orbits=True)
    assert p is not None and p.cross_orbit["method"]=="local_quotient_future_profiles"
    ref=_oracle(moves,tuple(map(len,rows)))
    _compare(p,ref)
    assert p.cross_orbit["max_future_profile_count"]>1
    print("noncommuting differing caps",p.cross_orbit)


def test_public_irreversible_collided_archive(tmp_path):
    n=8;rows,moves=_shared_resets(n);w=4;size=w*n
    matrices=[]
    for move in moves:
        M=[0]*(size*size)
        for f,m in enumerate(move):
            for i,j in enumerate(m):M[(f*w+j)*size+f*w+i]=1
        matrices.append((M,2))
    graph=GraphDefinition.matrix(size,1,matrices,[1,0,0,0]*n)
    ref=graph.exact_layers(2**n+1)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(graph,save_all_states=True)
    assert r.report["coupled_matrix_group_cross_orbit"][0]["method"]=="local_quotient_future_profiles"
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))


def test_clock_resume_retains_exact_proposal_after_block_deferral(monkeypatch):
    from multigpubfs import radix_layers as R
    n=4;_,moves=_shared_resets(n);w=4;size=w*n
    matrices=[]
    for move in moves:
        M=[0]*(size*size)
        for f,m in enumerate(move):
            for i,j in enumerate(m):M[(f*w+j)*size+f*w+i]=1
        matrices.append((M,2))
    g=GraphDefinition.matrix(size,1,matrices,[1,0,0,0]*n)
    check=lambda:None
    calls=[];scaled=R._scaled_digits;project=R._project_clock
    def observe_scaled(*a):
        calls.append("scaled");return scaled(*a)
    def observe_project(*a):
        calls.append("project");return project(*a)
    monkeypatch.setattr(R,"_scaled_digits",observe_scaled)
    monkeypatch.setattr(R,"_project_clock",observe_project)
    pending=[]
    assert R.session_radix_layers(g,check,None,traversal=True,deferred_clock=pending) is None
    assert len(pending)==1 and calls==["scaled"]
    result=R.session_radix_layers(g,check,None,traversal=True,resume_clock=pending)
    assert not pending and calls==["scaled","project"]
    assert result==R.compile_radix_layers(g,check)


def test_path_hidden_clock_is_resumed_if_product_refuses(monkeypatch):
    from time import perf_counter
    from multigpubfs import radix_layers as R, commuting_nearest as N, path_search as P
    n=4;_,moves=_shared_resets(n);w=4;size=w*n
    matrices=[]
    for move in moves:
        M=[0]*(size*size)
        for f,m in enumerate(move):
            for i,j in enumerate(m):M[(f*w+j)*size+f*w+i]=1
        matrices.append((M,2))
    g=GraphDefinition.matrix(size,1,matrices,[1,0,0,0]*n)
    calls=[];project=R._project_clock
    def observe_project(*a):
        calls.append("clock");return project(*a)
    def refuse_product(*a):
        calls.append("product");return None
    monkeypatch.setattr(R,"_project_clock",observe_project)
    monkeypatch.setattr(N,"compile_commuting_nearest",refuse_product)
    P._select_analytic_path(g,"nearest",None,perf_counter(),tune="auto",
                            native_requested=False,targets=[g.successor(g.start,0)],target_count=1)
    assert calls==["product","clock"]
