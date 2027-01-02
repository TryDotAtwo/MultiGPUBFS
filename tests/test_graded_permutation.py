from itertools import permutations
from math import factorial
from random import Random
from pathlib import Path
import importlib.util

from multigpubfs import GraphDefinition
from multigpubfs.graded_permutation import GradedPermutation

def swap(n,a,b):
    row=list(range(n));row[a],row[b]=row[b],row[a]
    return row

def sign(row):
    return sum(x>y for i,x in enumerate(row) for y in row[i+1:])%2

def reference(rows,root):
    frontier={root};seen=set(frontier);out=[frontier]
    while True:
        frontier={tuple(x[i] for i in row) for x in frontier for row in rows}-seen
        if not frontier:return out
        out.append(frontier);seen|=frontier

def pull(rows,n):
    permutations_by_grade=[[v for v in permutations(range(n)) if sign(v)==c] for c in (0,1)]
    index={v:i for vs in permutations_by_grade for i,v in enumerate(vs)}
    planes=[1,0];col=0;out=[{tuple(range(n))}]
    while True:
        opposite=1-col
        # Opposite plane is the previous layer. In-place update of each
        # bit reads its old value and the frozen current parity plane.
        for i,v in enumerate(permutations_by_grade[opposite]):
            bit=1<<i
            eligible=not planes[opposite]&bit and any(
                (planes[col]>>index[tuple(v[j] for j in row)])&1 for row in rows)
            if eligible:planes[opposite]|=bit
            else:planes[opposite]&=~bit
        if not planes[opposite]:return out
        out.append({v for i,v in enumerate(permutations_by_grade[opposite]) if planes[opposite]>>i&1})
        col=opposite

def test_discover_from_arbitrary_actions_and_exact_layers():
    rng=Random(837)
    for n in range(2,7):
        for _ in range(7):
            moves=[swap(n,*rng.sample(range(n),2)) for _ in range(rng.randrange(1,n+1))]
            # Arbitrary odd actions, together with actual inverse.
            row=rng.sample(range(n),n)
            if sign(row):
                inv=[row.index(i) for i in range(n)]
                moves.extend((row,inv))
            # Include fixed positions sharing repeated symbols; duplicates
            # outside active coordinates must not obstruct an injective chart.
            moves=[row+[n,n+1] for row in moves]
            graph=GraphDefinition.permutation(moves,list(range(n))+[0,0])
            proof=GradedPermutation.compile(graph)
            assert proof is not None
            degree=len(proof.coordinates)
            assert proof.domain==factorial(degree)
            assert pull(proof.moves,degree)==reference(proof.moves,tuple(range(degree)))

def test_even_or_missing_inverse_or_repeated_active_decline():
    assert GradedPermutation.compile(GraphDefinition.permutation([[1,2,0]], [0,1,2])) is None
    assert GradedPermutation.compile(GraphDefinition.permutation([[1,2,3,0]], [0,1,2,3])) is None
    assert GradedPermutation.compile(GraphDefinition.permutation([[1,0,2]], [0,0,1])) is None

def test_capacity_and_full_peer_matrix():
    n=15
    proof=GradedPermutation.compile(GraphDefinition.permutation([swap(n,i,i+1) for i in range(n-1)],list(range(n))))
    assert proof is not None and proof.domain==factorial(n)
    inv=[dict(free_bytes=80<<30)]*2
    guard=64<<20
    plan=proof.estimate(inv,[[True,True],[True,True]],terminal_capacity=4096,context_guard=guard)
    assert plan
    assert sum(plan["allocation_bytes"])==proof.domain//8+2*(n*(n-1)+8+4096*8)
    assert all(x<=80<<30 for x in plan["guarded_bytes"])
    assert proof.estimate(inv,[[True,True],[False,True]],terminal_capacity=4096,context_guard=guard) is None
    plan=proof.estimate([dict(free_bytes=160<<30), inv[1]],[[True,None],[None,True]],terminal_capacity=4096,context_guard=guard)
    assert plan["owner_word_ends"]==(proof.words,proof.words)
    assert plan["allocation_bytes"][1]==0

def test_actual_rapaport_eligibility():
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for n,k,accepted in ((7,1,True),(8,1,False),(14,1,False),(15,1,True),(15,4,False),(17,1,False)):
        proof=GradedPermutation.compile(module.graph(n,k))
        assert (proof is not None)==accepted
        if proof is not None and n==7:
            assert pull(proof.moves,n)==reference(proof.moves,tuple(range(n)))
            assert len(pull(proof.moves,n))==23
