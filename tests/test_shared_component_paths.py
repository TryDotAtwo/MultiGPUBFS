from collections import Counter
from itertools import product
from math import factorial
from types import SimpleNamespace
from multigpubfs.fitting_shared_paths import (_Alphabet,_component_alphabets,_group_nearest,
    _suffix_profiles,_GroupedSuffixProfiles,compile_fitting_shared_paths)
from multigpubfs.shared_schedule_counts import count_shared_window
from multigpubfs.structural_storage import ProofStorage
from test_affine_action_product import dense_affine
from test_fitting_shared_paths import replay,exact_distances


def block_reflections(q,n,block=2):
    eye=lambda:[[int(i==j) for j in range(n)] for i in range(n)]
    labels=[]
    for i in range(n):
        b=[0]*n;b[i]=1;labels.append((eye(),b))
    for j in range(0,n,block):
        A=eye()
        for i in range(j,min(j+block,n)):A[i][i]=-1
        labels.append((A,[0]*n))
    return dense_affine(q,n,labels)


def test_two_independent_shared_groups_exact_all_targets_and_count():
    graph=block_reflections(5,4)
    direct=exact_distances(graph,5**4)
    targets=[(i,state) for i,state in enumerate(direct)]
    proof=compile_fitting_shared_paths(graph,targets)
    assert proof and proof.witness[:3]==(0,0,tuple(graph.start))
    # Multiple targets with overlapping component projections.
    samples=[(i,state) for i,state in enumerate(direct) if i%11==1]
    proof=compile_fitting_shared_paths(graph,samples)
    expected=min((direct[t],i,t) for i,t in samples)
    assert proof.witness[:3]==expected and replay(graph,proof.witness[3])==expected[2]
    assert proof.facts["shared_path_independent_components"]==2
    t0=replay(graph,[0,1,4]);t1=replay(graph,[2,3,5]);targets=[(1,t0),(2,t1)]
    plan=compile_fitting_shared_paths(graph,targets,extra=2)
    assert plan is not None
    d=plan.proof.witness[0];maximum=d+2;expected=Counter()
    for length in range(d,maximum+1):
        for word in product(range(graph.generator_count),repeat=length):
            t=replay(graph,word)
            for idx,target in targets:
                if t==target:expected[idx,word]+=1
    actual=Counter((idx,word) for length in range(d,maximum+1)
                   for word,idx in plan.candidates(length,lambda:None))
    assert actual==expected
    hist,_=count_shared_window(plan.alphabet,plan.targets,d,maximum,lambda:None,work_allowance=10**7)
    wanted=Counter()
    for (_,word),c in expected.items():wanted[len(word)]+=c
    assert dict(hist)==wanted


def test_large_independent_shared_groups_direct():
    from time import perf_counter
    q,n=7,24;graph=block_reflections(q,n)
    target=replay(graph,tuple(i for i in range(n) for _ in range(q-1)))
    d=3*(n//2);count=factorial(d)//(3**(n//2))
    began=perf_counter()
    plan=compile_fitting_shared_paths(graph,[(0,target)],extra=0)
    elapsed=perf_counter()-began
    assert plan is not None and plan.proof.witness[0]==d
    assert plan.proof.facts["shared_path_independent_components"]==n//2
    assert plan.exact_count==count
    word,idx=next(plan.candidates(d,lambda:None))
    assert idx==0 and replay(graph,word)==target
    print("direct CPU",elapsed,"components",n//2,"distance",d,"exact words",count,
          "forward profiles",plan.proof.facts["shared_forward_profiles"],
          "reverse profiles",plan.facts["shared_window_reverse_profiles"])

def test_large_independent_shared_groups_public_count(tmp_path):
    from multigpubfs.api import open_session
    from time import perf_counter
    q,n=7,24;graph=block_reflections(q,n)
    target=replay(graph,tuple(i for i in range(n) for _ in range(q-1)))
    d=3*(n//2);count=factorial(d)//(3**(n//2))
    began=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        result=s.solve(graph,targets=[target],goal_mode="window",extra_steps=0,max_paths=1)
    elapsed=perf_counter()-began
    assert result.report["backend"]=="analytic_fitting_shared_window"
    assert result.report["d_min"]==d and result.report["shared_path_independent_components"]==n//2
    assert result.report["exact_window_word_count"]==count
    assert result.report["status"]=="INCOMPLETE"
    assert replay(graph,next(result.iter_paths())["generator_ids"])==target
    print("public CPU",elapsed,"components",n//2,"exact words",count)
