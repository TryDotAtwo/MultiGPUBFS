from itertools import product
from math import comb
from time import perf_counter
from multigpubfs.factor_fusion import fuse_factors
from multigpubfs.commuting_profiles import compile_commuting_profiles
from multigpubfs.structural_storage import ProofStorage
from test_cross_orbit_layers import _oracle,_compare


def _pairs(n):
    # Each pair's possible private states are 00,10,01; neither
    # individual coordinate determines the other. Every action also
    # resets a shared phase, so opposing types do not commute.
    local=tuple(product(range(2),range(3)));ids={s:i for i,s in enumerate(local)}
    rows=[tuple((i,) for i in range(len(local))) for _ in range(2*n)]
    moves=[]
    for owner in range(n):
        for side in (0,1):
            move=[]
            for f in range(2*n):
                move.append(tuple(ids[(int(f==owner+side*n) if f%n==owner else b,1+side)]
                                  for b,_ in local))
            moves.append(tuple(move))
    return rows,tuple(moves)


def _expected(n):
    # The last write's side must occur in the final assignment; an
    # unwritten pair remains zero. Every nonzero pair needs one write.
    return (1,)+tuple(2*comb(n,k)*(2**k-1) for k in range(1,n+1))


def _closed(rows,moves):
    out=[];local=[]
    for f,r in enumerate(rows):
        todo=[0];index={0:0};maps=[[] for _ in moves]
        for x in todo:
            for g,m in enumerate(moves):
                y=m[f][x]
                if y not in index:index[y]=len(todo);todo.append(y)
                maps[g].append(index[y])
        out.append(tuple((i,) for i in range(len(todo))))
        local.append(tuple(map(tuple,maps)))
    return out,tuple(zip(*local))


def test_exact_nonfunctional_pair_fusion():
    rows,moves=_pairs(5)
    p=fuse_factors(rows,moves,ProofStorage(None))
    assert p is not None
    ref=_oracle(moves,tuple(map(len,rows)))
    for layer in ref:
        for codes in layer:
            v=p.project_target(codes)
            assert v is not None and p.decode(v)==codes
    print("pair fusion",p.facts)



def _physical(n,product_action=_pairs):
    from multigpubfs import GraphDefinition
    rows,moves=product_action(n);w=len(rows[0]);size=w*len(rows)
    matrices=[]
    for move in moves:
        M=[0]*(size*size)
        for f,m in enumerate(move):
            for i,j in enumerate(m):M[(f*w+j)*size+f*w+i]=1
        matrices.append((M,2))
    return GraphDefinition.matrix(size,1,matrices,([1]+[0]*(w-1))*len(rows))


def test_large_public_nonfunctional_pair_fusion_and_inconsistent_target(tmp_path):
    from multigpubfs import open_session
    n=12;g=_physical(n);started=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g)
        assert r.execution_backend=="analytic_coupled_matrix"
        f=r.report["coupled_matrix_group_cross_orbit"][0]
        assert f["factor_fusion_original_factors"]==2*n and f["factor_fusion_retained_factors"]==n
        assert f["factor_fusion_dominance_only"]
        assert r.layer_sizes==list(_expected(n))
        print("public fused",sum(r.layer_sizes),perf_counter()-started,f)
        # Every factor has a locally reachable private-one value at
        # flag 1; the two members of one pair cannot both have it.
        t=g.start
        for label in range(0,2*n,2):t=g.successor(t,label)
        bad=list(t);off=n*6
        bad[off:off+6]=[0,0,0,0,1,0]
        # Full public auto path includes the cold selector.
        z=perf_counter()
        p=s.solve(g,targets=[bad,t])
        assert p.report["d_min"]==n
        assert p.report["factor_fusion_inconsistent_targets"]==1
        assert p.report["backend"]=="analytic_symbolic_product_path"
        word=list(p.iter_paths())[0]
        assert word["target_index"]==1
        q=g.start
        for label in word["generator_ids"]:q=g.successor(q,label)
        assert q==t
        print("full fused path",perf_counter()-z)



def test_small_complete_fused_decoder_and_symbolic_plan():
    rows,moves=_closed(*_pairs(10))
    # The complete graph has 116,051 states; use independent
    # combinatorics for the large case and every physical tuple for
    # the smaller projection proof (above), not an unnecessary rerun.
    p=compile_commuting_profiles(rows,moves,lambda:None,exact_local_orbits=True)
    assert p is not None and p.layer_sizes()==_expected(10)
    assert p.cross_orbit["factor_fusion_retained_factors"]==10


def test_public_nonfunctional_pair_window_original_words(tmp_path):
    from math import factorial
    from multigpubfs import open_session
    n=8;g=_physical(n);t=g.start
    for i in range(0,2*n,2):t=g.successor(t,i)
    with open_session(gpus=1,output_root=tmp_path) as s:
        p=s.solve(g,targets=[t],goal_mode="window",extra_steps=0,max_paths=3)
        assert p.report["d_min"]==n
        assert p.report["exact_window_word_count"]==factorial(n)
        for r in p.iter_paths():
            q=g.start
            for i in r["generator_ids"]:q=g.successor(q,i)
            assert q==t


def _unequal_pairs(n):
    rows,moves=_pairs(n);moves=list(moves)
    local=tuple(product(range(2),range(3)));ids={s:i for i,s in enumerate(local)}
    for i in range(n):
        # Same right action as existing label 2*i, but a distinct
        # left zero-write; hence strict unequal nested partitions.
        m=list(moves[2*i])
        m[i]=tuple(ids[(0,1)] for b,p in local)
        moves.append(tuple(m))
    return rows,tuple(moves)


def test_dominant_fusion_allows_unequal_label_partitions():
    from multigpubfs.factor_dependencies import _classes
    rows,moves=_closed(*_unequal_pairs(5))
    p=fuse_factors(rows,moves,ProofStorage(None),dominance_only=True)
    assert p is not None and p.facts["factor_fusion_retained_factors"]==5
    assert p.facts["factor_fusion_equal_partition_trials"]==0
    for group,states in zip(p.groups,p.states):
        i,j=group
        _,a=_classes(tuple(m[i] for m in moves));_,b=_classes(tuple(m[j] for m in moves))
        assert a!=b
        assert len(states)*len({x&y for x,y in zip(a,b)})<len(rows[i])*len(set(a))+len(rows[j])*len(set(b))
    ref=_oracle(moves,tuple(map(len,rows)))
    for layer in ref:
        for codes in layer:
            assert p.decode(p.project_target(codes))==codes


def test_unequal_partition_large_exact_histogram():
    n=14;rows,moves=_closed(*_unequal_pairs(n))
    p=compile_commuting_profiles(rows,moves,lambda:None,exact_local_orbits=True)
    # For a final all-right assignment with one unused pair, a last
    # zero-write can set phase1 at cost one extra step. All other
    # valid phases already use one action per nonzero pair.
    hist=(1,)+tuple(2*comb(n,k)*(2**k-1)+comb(n,k-1) for k in range(1,n+1))
    assert p is not None and p.layer_sizes()==hist
    assert p.cross_orbit["factor_fusion_retained_factors"]==n
    assert sum(hist)==2*3**n-2**n



def test_public_unequal_partition_exact_histogram(tmp_path):
    from multigpubfs import open_session
    n=10;g=_physical(n,_unequal_pairs)
    hist=(1,)+tuple(2*comb(n,k)*(2**k-1)+comb(n,k-1) for k in range(1,n+1))
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g)
        assert r.layer_sizes==list(hist)
        f=r.report["coupled_matrix_group_cross_orbit"][0]
        assert f["factor_fusion_retained_factors"]==n
        assert f["factor_fusion_equal_partition_trials"]==0


def test_fusion_accepts_orbit_much_smaller_than_ambient_capacity():
    n=257
    rows=(tuple((i,) for i in range(n)),)*2
    cycle=tuple((i+1)%n for i in range(n));zero=(0,)*n
    moves=((cycle,zero),(zero,cycle))
    p=fuse_factors(rows,moves,ProofStorage(None),dominance_only=True)
    assert p is not None and len(p.rows)==1
    assert p.facts["factor_fusion_original_capacity"]==n*n
    assert p.facts["factor_fusion_reduced_capacity"]==2*n-1
    assert p.facts["factor_fusion_work"]==8*n
    assert p.project_target((1,1)) is None
    for i in range(n):
        assert p.decode(p.project_target((i,0)))==(i,0)
        assert p.decode(p.project_target((0,i)))==(0,i)


def test_wide_pair_can_complete_with_actual_work_lease():
    n=257
    rows=(tuple((i,) for i in range(n)),)*2
    cycle=tuple((i+1)%n for i in range(n));zero=(0,)*n
    moves=((cycle,zero),(zero,cycle))
    p=fuse_factors(rows,moves,ProofStorage(None))
    assert p is not None and p.facts["factor_fusion_wide_trials"]==1
    assert p.facts["factor_fusion_work"]==8*n
    assert p.facts["factor_fusion_reduced_capacity"]==2*n-1


def test_monotone_pair_refusal_needs_no_full_product():
    from multigpubfs.factor_fusion import _pair_orbit
    n=101;rows=(tuple((i,) for i in range(n)),)*2
    cycle=tuple((i+1)%n for i in range(n));identity=tuple(range(n))
    moves=((cycle,identity),(identity,cycle))
    read=0
    def add(n):
        nonlocal read
        read+=n
    assert _pair_orbit(rows,moves,0,1,ProofStorage(None),add,reject_at=2*n) is None
    assert read<2+4*2*n


def test_pair_orbit_rechecks_live_memory_on_actual_growth(monkeypatch):
    import pytest
    from multigpubfs import structural_storage as storage
    from multigpubfs.factor_fusion import _pair_orbit
    calls=0
    def available():
        nonlocal calls
        calls+=1
        return {"available_bytes": (1<<30) if calls==1 else 0}
    monkeypatch.setattr(storage,"inventory",available)
    n=17;rows=(tuple((i,) for i in range(n)),)*2
    cycle=tuple((i+1)%n for i in range(n));zero=(0,)*n
    with pytest.raises(storage.ProofStorageExceeded):
        _pair_orbit(rows,((cycle,zero),(zero,cycle)),0,1,ProofStorage(None),lambda n:None,reject_at=2*n)
    assert calls>=2


def _grouped_exclusive(n,arity):
    local=tuple(product(range(2),range(arity+1)));ids={s:i for i,s in enumerate(local)}
    rows=tuple(tuple((i,) for i in range(len(local))) for _ in range(n*arity))
    moves=[]
    for owner in range(n):
        for side in range(arity):
            moves.append(tuple(tuple(ids[(int(f//n==side) if f%n==owner else b,side+1)]
                                     for b,_ in local)
                               for f in range(n*arity)))
    return rows,tuple(moves)


def test_arbitrary_arity_group_fusion_preserves_every_physical_tuple():
    for arity in (3,4,5):
        coded,moves=_closed(*_grouped_exclusive(3,arity))
        # The compact input may rationally retain smaller certified
        # groups under its lower acquisition lease.
        compact=fuse_factors(coded,moves,ProofStorage(None),dominance_only=True)
        assert compact is not None
        rows=tuple(tuple(tuple(int(i==j) for j in range(len(r))) for i in range(len(r))) for r in coded)
        p=fuse_factors(rows,moves,ProofStorage(None),dominance_only=True)
        assert p is not None
        assert all(len(s)==arity for s in p.groups)
        assert p.facts["factor_fusion_multi_trials"]==3
        for layer in _oracle(moves,tuple(map(len,rows))):
            for codes in layer:
                assert compact.decode(compact.project_target(codes))==codes
                assert p.decode(p.project_target(codes))==tuple(v for r,i in zip(rows,codes) for v in r[i])


def test_arbitrary_arity_public_full_histogram(tmp_path):
    from multigpubfs import open_session
    n=8;arity=4;g=_physical(n,lambda n:_grouped_exclusive(n,arity))
    hist=(1,)+tuple(arity*comb(n,k)*(arity**k-(arity-1)**k) for k in range(1,n+1))
    start=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g)
        assert r.layer_sizes==list(hist)
        f=r.report["coupled_matrix_group_cross_orbit"][0]
        assert f["factor_fusion_retained_factors"]==n
        assert all(len(x["factors"])==arity for x in f["factor_fusion_groups"])
        print("multiway public",sum(hist),perf_counter()-start,f)


def test_nonfunctional_parity_constraint_has_full_pair_projections():
    # The short local maps are reversible but have different label
    # partitions. Width accounts for real physical catalogue reads.
    rows=tuple(tuple((v,)*16 for v in range(4)) for _ in range(3))
    increments=((1,1,0),(1,0,1),(0,1,1),(2,0,0),(0,2,0),(0,0,2))
    moves=tuple(tuple(tuple((x+a)%4 for x in range(4)) for a in inc) for inc in increments)
    p=fuse_factors(rows,moves,ProofStorage(None))
    assert p is not None and p.groups==((0,1,2),)
    assert p.facts["factor_fusion_full_pairs"]==3
    assert p.facts["factor_fusion_reduced_capacity"]==32
    for state in product(range(4),repeat=3):
        code=p.project_target(state)
        if sum(state)%2:assert code is None
        else:assert p.decode(code)==tuple(x for v in state for x in (v,)*16)


def test_public_multiway_nearest_and_window_preserves_original_labels(tmp_path):
    from math import factorial
    from multigpubfs import open_session
    n=6;k=4;g=_physical(n,lambda n:_grouped_exclusive(n,k));target=g.start
    for i in range(n):target=g.successor(target,i*k)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[target])
        assert r.report["d_min"]==n and r.report["factor_fusion_retained_factors"]==n
        for row in r.iter_paths():
            x=g.start
            for label in row["generator_ids"]:x=g.successor(x,label)
            assert x==target
        r=s.solve(g,targets=[target],goal_mode="window",extra_steps=0,max_paths=3)
        assert r.report["d_min"]==n and r.report["factor_fusion_retained_factors"]==n
        assert r.report["exact_window_word_count"]==factorial(n)
        for row in r.iter_paths():
            x=g.start
            for label in row["generator_ids"]:x=g.successor(x,label)
            assert x==target
