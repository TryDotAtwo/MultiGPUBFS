from collections import Counter,deque
from itertools import product
from math import factorial
from types import SimpleNamespace
import random
import pytest
from multigpubfs.fitting_shared_paths import compile_fitting_shared_paths,_Alphabet,_suffix_profiles
from multigpubfs.shared_schedule_counts import count_shared_window
from multigpubfs.structural_storage import ProofStorage
from test_fitting_shared_paths import alias_graph,replay
from test_fitting_coupled_product import reflection_graph


@pytest.mark.parametrize("q",[4,6,12])
def test_shared_schedule_counts_all_labelled_words(q):
    graph=alias_graph(q);t0=tuple(graph.start);t1=replay(graph,[2,1])
    targets=[(0,t0),(1,t1)]
    plan=compile_fitting_shared_paths(graph,targets,extra=4)
    assert plan is not None
    hist,receipt=count_shared_window(plan.alphabet,plan.targets,0,4,lambda:None,work_allowance=10**7)
    expected=Counter()
    for length in range(5):
        for word in product(range(graph.generator_count),repeat=length):
            if replay(graph,word) in (t0,t1):expected[length]+=1
    assert dict(hist)==expected
    assert receipt["shared_window_count_status"]=="EXACT"


def test_random_general_map_counts_against_full_word_dp():
    rng=random.Random(81022)
    for _ in range(100):
        widths=tuple(rng.randrange(2,4) for _ in range(rng.randrange(2,4)))
        maps=[]
        for i,n in enumerate(widths):
            identity=tuple(range(n));local=[]
            for j in range(len(widths)):
                local.append(tuple(rng.randrange(n) for _ in range(n)) if i==j else identity)
            local.extend(tuple(rng.randrange(n) for _ in range(n)) for _ in range(2))
            local.extend((identity,local[0]))
            maps.append(tuple(local))
        model=SimpleNamespace(states=tuple(tuple((i,) for i in range(n)) for n in widths),maps=maps)
        alphabet=_Alphabet.from_model(model,ProofStorage(None),need_reverse=True)
        if alphabet is None:continue
        states=tuple(product(*(range(n) for n in widths)));root=(0,)*len(widths)
        targets=rng.sample(list(states),min(3,len(states)));maximum=rng.randrange(1,6)
        hist=Counter();counts={root:1}
        for d in range(maximum+1):
            n=sum(counts.get(t,0) for t in targets)
            if n:hist[d]=n
            following=Counter()
            for state,n in counts.items():
                for move,aliases in zip(alphabet.moves,alphabet.aliases):
                    child=tuple(m[x] for m,x in zip(move,state));following[child]+=n*len(aliases)
            counts=following
        if not hist:continue
        suffix=tuple((i,t,_suffix_profiles(alphabet,t,maximum,ProofStorage(None))) for i,t in enumerate(targets))
        result,receipt=count_shared_window(alphabet,suffix,min(hist),maximum,lambda:None,work_allowance=10**7)
        assert dict(result)==hist


def test_count_allowance_is_explicit_refusal_not_zero():
    graph=alias_graph(6);plan=compile_fitting_shared_paths(graph,[(0,tuple(graph.start))],extra=4)
    result,receipt=count_shared_window(plan.alphabet,plan.targets,0,4,lambda:None,work_allowance=0)
    assert result is None and receipt["shared_window_count_status"]!="EXACT"


def test_large_shortest_reflection_count():
    q,n=7,24;graph=reflection_graph(q,n)
    # Every target coordinate is -1. Exactly one shared reflection
    # plus one positive private step per axis is uniquely optimal.
    target=replay(graph,tuple(i for i in range(n) for _ in range(q-1)))
    plan=compile_fitting_shared_paths(graph,[(0,target)],extra=0)
    assert plan and plan.proof.witness[0]==n+1
    # Each private label must precede the reflection; permutations of
    # the n distinct private labels give n! optimal words.
    assert plan.exact_count==factorial(n),plan.facts
    assert plan.facts["commuting_window_lengths"]==[{"length":n+1,"count":factorial(n)}]
    print("exact words",plan.exact_count,"receipt",plan.facts)

def test_public_massive_exact_histogram_with_one_output(tmp_path):
    from multigpubfs.api import open_session
    from time import perf_counter
    q,n=7,24;graph=reflection_graph(q,n)
    target=replay(graph,tuple(i for i in range(n) for _ in range(q-1)))
    began=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        result=s.solve(graph,targets=[target],goal_mode="window",extra_steps=1,max_paths=1)
    elapsed=perf_counter()-began
    assert result.report["backend"]=="analytic_fitting_shared_window"
    assert result.report["status"]=="INCOMPLETE" and result.report["d_min"]==25
    assert result.report["exact_window_word_count"]==2*factorial(n)
    assert result.report["commuting_window_lengths"]==[
        {"length":25,"count":factorial(n)},{"length":26,"count":factorial(n)}]
    rows=list(result.iter_paths());assert len(rows)==1 and replay(graph,rows[0]["generator_ids"])==target
    print("public CPU elapsed",elapsed,"words",result.report["exact_window_word_count"],
          "work",result.report["shared_count_work"],"allowance",result.report["shared_count_allowance"])


def test_explicit_deadline_preserves_streaming_contract(tmp_path):
    from multigpubfs.api import open_session
    graph=alias_graph(6);target=replay(graph,[2,1])
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(graph,targets=[target],goal_mode="window",extra_steps=1,max_seconds=30)
    assert r.report["backend"]=="analytic_fitting_shared_window" and r.report["status"]=="COMPLETE"
    assert r.report["shared_window_count_before_output"]=="DEFERRED_OUTPUT_DEADLINE"
    assert r.report["shared_window_count_status"]=="EXACT_FROM_COMPLETE_OUTPUT"
    assert r.report["exact_window_word_count"]==r.report["path_count"]
    assert all(replay(graph,row["generator_ids"])==target for row in r.iter_paths())
