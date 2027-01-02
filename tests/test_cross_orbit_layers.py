from collections import Counter
from itertools import permutations,product
from random import Random
from time import perf_counter

from multigpubfs import GraphDefinition,open_session
from multigpubfs.coupled_layers import compile_coupled_layers
from multigpubfs.matrix_coupled_layers import compile_coupled_matrix_layers
from multigpubfs.cross_orbit_layers import compile_cross_orbit_layers
from multigpubfs.structural_storage import ProofStorage
from test_commuting_split import _shared_groups


def _oracle(moves,sizes):
    root=(0,)*len(sizes);seen={root};layers=[{root}]
    while True:
        nxt={tuple(m[v] for m,v in zip(move,x)) for x in layers[-1] for move in moves}-seen
        if not nxt:return layers
        seen|=nxt;layers.append(nxt)


def _compare(plan,ref):
    assert plan is not None
    assert plan.layer_sizes()==tuple(map(len,ref))
    for d,layer in enumerate(ref):
        states=list(plan.iter_layer_states(d))
        assert len(states)==len(set(states))==len(layer)
        assert set(states)==set(map(tuple,layer))


def _overlap_maps(n,common_nonabelian=True,natural=False,shuffle=False):
    # Two commuting nonabelian alphabets with a genuinely shared
    # regular C2 or S3 coordinate. The two actions on common S3
    # are left and right multiplication, respectively.
    S=tuple(permutations(range(3)))
    e=(0,1,2);x=(1,0,2);y=(0,2,1)
    C=S if common_nonabelian else (0,1)
    D=tuple(range(3)) if natural else S
    local=tuple(product(D,D,C));idx={v:i for i,v in enumerate(local)}
    def mul(a,b):return tuple(a[i] for i in b)
    moves=[]
    for axis in (0,1):
        variants=[(j,e if common_nonabelian else 0) for j in range(n+1)]
        variants+=([(0,x),(0,y)] if common_nonabelian else [(0,1)])
        for variant,common in variants:
            m=[]
            for f in range(n):
                s=y if variant==f+1 else x
                t=[]
                for a,b,c in local:
                    pair=[a,b]
                    pair[axis]=s[pair[axis]] if natural else mul(s,pair[axis])
                    cp=((mul(common,c) if axis==0 else mul(c,common))
                        if common_nonabelian else c^common)
                    t.append(idx[tuple(pair)+(cp,)])
                m.append(tuple(t))
            moves.append(tuple(m))
    if shuffle:Random(177).shuffle(moves)
    rows=[tuple((i,) for i in range(len(local))) for _ in range(n)]
    return rows,tuple(moves)


def test_nonabelian_overlap_profiles_physical_archive_oracle():
    for natural in (False,True):
        for shared in (False,True):
            rows,moves=_overlap_maps(3,shared,natural,shuffle=True)
            ref=_oracle(moves,tuple(map(len,rows)))
            p=compile_cross_orbit_layers(rows,moves,ProofStorage(None),exact_local_orbits=True)
            assert p is not None, (natural,shared,len(moves),sum(map(len,ref)))
            assert p.cross_orbit["intersection"]==(6 if shared else 2)
            _compare(p,ref)
            print("overlap",natural,shared,p.cross_orbit)


def _subgroup_hist(n):
    e=(0,1,2);x=(1,0,2);y=(0,2,1)
    root=(e,)*n;seen={root};layers=[{root}]
    while True:
        nxt=set()
        for state in layers[-1]:
            for label in range(n+1):
                nxt.add(tuple(tuple(p[i] for i in (y if label==f+1 else x))
                              for f,p in enumerate(state)))
        nxt-=seen
        if not nxt:return tuple(map(len,layers))
        seen|=nxt;layers.append(nxt)


def test_fully_shared_public_exact_large_histogram(tmp_path):
    n=7;g=_shared_groups(n);h=_subgroup_hist(n)
    expected=[0]*(2*len(h)-1)
    for i,a in enumerate(h):
        for j,b in enumerate(h):expected[i+j]+=a*b
    assert sum(expected)==4*9**n
    started=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_permutation"
    assert r.layer_sizes==expected
    facts=r.report["coupled_permutation_cross_orbit"]
    assert facts["intersection"]==1
    assert facts["orbit_A"]==facts["orbit_B"]==2*3**n
    print("fully shared full layers",sum(expected),"seconds",perf_counter()-started,facts)


def test_fully_shared_matrix_and_permutation_archive(tmp_path):
    p=_shared_groups(2)
    ref=p.exact_layers(36**2)
    _compare(compile_coupled_layers(p,None),ref)
    with open_session(gpus=1,output_root=tmp_path/"perm") as s:
        r=s.bfs(p,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_permutation"
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))
    n=len(p.start)
    moves=[([int(j==move[i]) for i in range(n) for j in range(n)],n+1)
           for move in p.action["generators"]]
    g=GraphDefinition.matrix(n,1,moves,p.start)
    _compare(compile_coupled_matrix_layers(g),ref)
    with open_session(gpus=1,output_root=tmp_path/"matrix") as s:
        r=s.bfs(g,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.report["coupled_matrix_group_cross_orbit"][0]["intersection"]==1
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))


def test_commutation_lease_resumes_without_rechecking_resolved_pairs():
    from multigpubfs.commuting_layers import ClassCommutation,alias_independence
    rows,moves=_overlap_maps(3,True,False,shuffle=True)
    storage=ProofStorage(None);initial=alias_independence(moves,storage)
    a=ClassCommutation(moves,storage,initial,bounded_catalogue=True)
    a.refine(max_reads=a.input_reads)
    done=a.checked;spent=a.reads;remaining=a.remaining_read_bound()
    assert done>0 and remaining>0
    actual=a.refine(max_reads=spent+remaining)
    b=ClassCommutation(moves,ProofStorage(None),initial,bounded_catalogue=True)
    expected=b.refine()
    assert actual==expected and a.checked==b.checked
    assert a.reads==b.reads and a.remaining_read_bound()==0
