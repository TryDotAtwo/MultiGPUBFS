from itertools import permutations
from pathlib import Path
import importlib.util
from math import factorial
from random import Random

def reference(neighbors,root):
    current={root};seen=set(current);layers=[current]
    while True:
        current={v for u in current for v in neighbors[u]}-seen
        if not current:return layers
        seen|=current;layers.append(current)

def trit_pull(neighbors,root,rng):
    n=len(neighbors);width=20;powers=[3**i for i in range(width)]
    words=[0]*((n+width-1)//width)
    words[root//width]=powers[root%width]
    current=1;layers=[{root}]
    def trit(v):return words[v//width]//powers[v%width]%3
    while True:
        previous=3-current;next_set=set()
        order=list(range(len(words)));rng.shuffle(order)
        for word in order:
            old=words[word];new=0
            for lane in range(width):
                vertex=word*width+lane
                if vertex>=n:break
                value=old//powers[lane]%3
                if value==current:new+=current*powers[lane]
                elif not value and any(trit(v)==current for v in neighbors[vertex]):
                    new+=previous*powers[lane];next_set.add(vertex)
            words[word]=new
        # No read of current membership can change within this layer.
        assert {v for v in range(n) if trit(v)==current}==layers[-1]
        if not next_set:return layers
        assert {v for v in range(n) if trit(v)==previous}==next_set
        layers.append(next_set);current=previous

def test_ternary_word_update_arbitrary_order():
    rng=Random(3945)
    for n in range(1,101):
        for _ in range(4):
            edges=[set() for _ in range(n)]
            for i in range(n):
                for j in range(i,n):
                    if rng.randrange(1+n)==0:
                        edges[i].add(j);edges[j].add(i)
            root=rng.randrange(n)
            assert trit_pull(edges,root,rng)==reference(edges,root)

def test_actual_m2_distinct_and_repeated_nonbipartite():
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rng=Random(458)
    for n,k in ((7,1),(7,2),(8,2)):
        graph=module.graph(n,k);vertices=sorted(set(permutations(graph.start)))
        index={v:i for i,v in enumerate(vertices)}
        edges=[{index[tuple(v[i] for i in row)] for row in graph.action["generators"]} for v in vertices]
        assert all(u in edges[v] for u,adj in enumerate(edges) for v in adj)
        root=index[tuple(graph.start)]
        assert trit_pull(edges,root,rng)==reference(edges,root)
        assert sum(map(len,reference(edges,root)))==factorial(n)//factorial(k)

def test_native_geometry_reaches_actual_m2_and_requires_atomic_link():
    from multigpubfs.ternary_permutation import TernaryPermutation
    from multigpubfs import GraphDefinition
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for n,k in ((14,1),(15,1),(15,4)):
        proof=TernaryPermutation.compile(module.graph(n,k))
        assert proof is not None and proof.full_domain
        assert proof.domain==factorial(n)//factorial(k)
        assert 4*proof.words==4*((proof.domain+19)//20)
    proof=TernaryPermutation.compile(module.graph(15,4))
    inv=[dict(free_bytes=12<<30)]
    plan=proof.estimate(inv,[[True]],terminal_capacity=4096,context_guard=64<<20)
    assert plan and plan["guarded_bytes"][0]<12<<30<proof.domain//4
    inv=[dict(free_bytes=6<<30)]*2
    assert proof.estimate(inv,[[True,True],[None,True]],terminal_capacity=4096,context_guard=64<<20) is None
    assert proof.estimate(inv,[[True,True],[True,True]],terminal_capacity=4096,context_guard=64<<20)
    assert TernaryPermutation.compile(GraphDefinition.permutation([[1,2,0]],[0,1,2])) is None
