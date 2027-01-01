from random import Random
from multigpubfs.commuting_layers import ClassCommutation,certified_independence,alias_independence
from multigpubfs.structural_storage import ProofStorage
from multigpubfs.commuting_nearest import compile_commuting_nearest
from multigpubfs.commuting_window import compile_commuting_window
from multigpubfs import open_session
from test_commuting_component_profiles import _different_shared_maps
from test_commuting_nearest import _distances,_verify
from test_commuting_window import _brute


def _oracle(moves):
    return tuple(sum(1<<j for j,b in enumerate(moves) if i!=j and all(
        all(p[q[x]]==q[p[x]] for x in range(len(p))) for p,q in zip(a,b)))
                 for i,a in enumerate(moves))


def test_full_and_budgeted_class_relations_are_exact_or_safe_subsets():
    rng=Random(442)
    for _ in range(180):
        sizes=[rng.randint(2,6) for _ in range(rng.randint(1,4))]
        moves=tuple(tuple(tuple(rng.randrange(n) for _ in range(n)) for n in sizes)
                    for _ in range(rng.randint(2,8)))
        ref=_oracle(moves)
        s=ProofStorage(None)
        alias=alias_independence(moves,s)
        full=ClassCommutation(moves,s,alias)
        assert full.refine()==ref
        bounded=ClassCommutation(moves,ProofStorage(None),alias,bounded_catalogue=True)
        relation=bounded.refine(max_reads=bounded.input_reads)
        assert all(a & ~b ==0 for a,b in zip(relation,ref))
        assert all(a & ~b ==0 for a,b in zip(alias,relation))
        assert bounded.reads<=bounded.input_reads
        assert bounded.pair_occurrences<=bounded.input_reads


def test_identical_indexed_map_pairs_shared_across_factors():
    p=(1,2,0);q=(2,0,1)
    n=30
    moves=tuple((p,)*n if g%2 else (q,)*n for g in range(12))
    cert=ClassCommutation(moves,ProofStorage(None))
    assert cert.possible_occurrences==n
    assert cert.read_bound==12
    assert cert.refine()==_oracle(moves)
    assert cert.checked==1 and cert.reads==12


def test_nonalias_nearest_and_window_now_admitted(tmp_path):
    g=_different_shared_maps(3)
    rng=Random(10)
    # Each local private orbit has 8 states; shared factor has four.
    dist=_distances(g,4*8**3)
    states=list(dist)
    for _ in range(10):
        goals=list(enumerate(rng.sample(states,3)))
        p=compile_commuting_nearest(g,goals)
        _verify(g,p,goals,dist)
        assert p.facts["commutation_class_examined_pairs"]==1
        assert p.facts["commutation_class_actual_reads"]==16
    target=tuple(g.successor(g.successor(g.start,0),2))
    window=compile_commuting_window(g,[(0,target)],2)
    minimum=window.proof.witness[0]
    d,sets=_brute(g,[target],minimum+2)
    assert d==minimum
    for length in range(d,d+3):
        got=list(window.candidates(length,lambda:None))
        assert len(got)==len(set(got)) and set(got)==sets.get(length,set())
    with open_session(gpus=1,output_root=tmp_path) as s:
        near=s.solve(g,targets=[list(target)])
        win=s.solve(g,targets=[list(target)],goal_mode="window",extra_steps=2)
    assert near.report["backend"]=="analytic_commuting_separator_path"
    assert win.report["backend"]=="analytic_commuting_separator_window"
    assert win.report["commutation_class_examined_pairs"]==1
    assert win.report["exact_window_word_count"]==sum(map(len,sets.values()))


def test_bounded_catalogue_large_number_of_distinct_small_maps():
    from itertools import product
    moves=tuple((m,) for m in product(range(3),repeat=3))
    proof=ClassCommutation(moves,ProofStorage(None),bounded_catalogue=True)
    assert proof.possible_occurrences>proof.input_reads
    assert proof.pair_occurrences==proof.input_reads
    relation=proof.refine(max_reads=proof.input_reads)
    expected=_oracle(moves)
    assert all(a & ~b ==0 for a,b in zip(relation,expected))
    assert proof.reads<=proof.input_reads
