from random import Random
from types import SimpleNamespace
from collections import Counter

from multigpubfs.binary_affine_normal_counts import count_binary_normal_words
from multigpubfs.binary_affine_normal_nearest import _apply
from multigpubfs.binary_matrix_hull import compile_binary_matrix_hull
from test_binary_matrix_normal_nearest import _graph,_invertible


def test_binary_fourier_words_with_aliases_and_loops():
    rng=Random(808)
    for _ in range(100):
        r=rng.randrange(2,6);I=tuple(1<<j for j in range(r));A=_invertible(r,rng,r)
        if A==I:A=tuple(v^(2 if i==0 else 0) for i,v in enumerate(A))
        pure=[rng.randrange(1,1<<r),0]+[rng.randrange(1<<r) for _ in range(rng.randrange(1,5))]
        b=rng.randrange(1<<r);aliases=rng.randrange(1,4)
        cols=tuple([I]*len(pure)+[A]*aliases);bias=tuple(pure+[b]*aliases)
        chart=SimpleNamespace(bits=r,columns=cols,biases=bias,encode=lambda x:[(x>>j)&1 for j in range(r)]+[1])
        goals=rng.sample(range(1<<r),3);limit=5
        exact,_=count_binary_normal_words(chart,list(enumerate(goals)),limit,lambda:None)
        current={0:1};expected=[]
        for t in range(limit+1):
            expected.append(sum(current.get(g,0) for g in goals))
            nxt=Counter()
            for x,w in current.items():
                for a,y in zip(cols,bias):nxt[_apply(a,x)^y]+=w
            current=nxt
        assert exact==tuple(expected)


def test_large_factored_character_counts():
    from test_permutation_binary_hull import truth_table_graph
    from multigpubfs.permutation_binary_hull import compile_permutation_binary_hull
    g=truth_table_graph(5,blocks=6)
    h=compile_permutation_binary_hull(g)
    target=tuple(h.decode([1]*h.bits+[1]))
    counts,metrics=count_binary_normal_words(h,[(0,target)],8,lambda:None,require_gain=True)
    # Six required independent translations at the shortest layer;
    # their distinct orderings are all valid. The full longer-layer
    # count is also checked against the factored character recurrence.
    assert counts==(0,0,0,0,0,0,720,0,524160)
    assert max(x[2] for x in metrics)==60
    assert max(x[3] for x in metrics)==29791


def test_arbitrary_shared_word_merging_counts():
    rng=Random(7781)
    for _ in range(70):
        r=rng.randrange(2,5);I=tuple(1<<j for j in range(r))
        pure=[rng.randrange(1,1<<r),0,rng.randrange(1<<r)]
        shared=[];shared_bias=[]
        for __ in range(rng.randrange(2,4)):
            A=_invertible(r,rng,r)
            if A==I:A=tuple(v^(2 if i==0 else 0) for i,v in enumerate(A))
            b=rng.randrange(1<<r);n=rng.randrange(1,3)
            shared.extend([A]*n);shared_bias.extend([b]*n)
        cols=tuple([I]*len(pure)+shared);bias=tuple(pure+shared_bias)
        chart=SimpleNamespace(bits=r,columns=cols,biases=bias,encode=lambda x:[(x>>j)&1 for j in range(r)]+[1])
        targets=rng.sample(range(1<<r),min(3,1<<r));limit=4
        got,_=count_binary_normal_words(chart,list(enumerate(targets)),limit,lambda:None)
        current={0:1};expected=[]
        for t in range(limit+1):
            expected.append(sum(current.get(x,0) for x in targets));nxt=Counter()
            for x,w in current.items():
                for A,b in zip(cols,bias):nxt[_apply(A,x)^b]+=w
            current=nxt
        assert got==tuple(expected)
