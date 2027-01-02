from collections import Counter
from random import Random
from multigpubfs.modular_affine_chart import compile_modular_affine_chart
from multigpubfs.modular_affine_normal_counts import count_modular_normal_words,_factored_counts
from multigpubfs.structural_storage import ProofStorage
from test_modular_affine_normal_nearest import graph_affine


def test_modular_counts_all_words():
    from multigpubfs import GraphDefinition
    rng=Random(90732)
    for q,d in [(3,1),(4,2),(6,2),(8,2),(9,3),(12,2)]:
        for trial in range(4):
            A=((1,1),(0,1));B=((1,0),(1,1))
            g=graph_affine(q,(d,d),[(A,(d,0)),(B,(0,d))])
            raw=g.to_dict()["action"]["generators"];n=g.state_elements
            # Original shared and pure aliases and identity loops.
            extra=[(raw[rng.randrange(len(raw))]["matrix"],q),
                   ([int(i==j) for i in range(n) for j in range(n)],q)]
            g=GraphDefinition.matrix(n,1,[(a["matrix"],q) for a in raw]+extra,g.start)
            chart=compile_modular_affine_chart(g,lambda:None)
            targets=[tuple(g.start),tuple(g.successor(g.start,0))]
            got,_=count_modular_normal_words(chart,list(enumerate(targets)),4,lambda:None)
            current={tuple(g.start):1};want=[]
            for t in range(5):
                want.append(sum(current.get(x,0) for x in targets));nxt=Counter()
                for x,w in current.items():
                    for label in range(g.generator_count):nxt[tuple(g.successor(list(x),label))]+=w
                current=nxt
            assert got==tuple(want)


def test_factored_catalogues_with_nontrivial_smith_embedding():
    rng=Random(19)
    q=12
    for trial in range(30):
        a=(2,4,0);b=(0,0,3)
        groups={}
        for _ in range(rng.randrange(1,4)):
            cat=tuple(rng.choice([(0,0,0),a,b,(4,8,0),(0,0,6)]) for _ in range(rng.randrange(1,5)))
            groups[cat]=rng.randrange(1,4)
        target=rng.choice([a,b,(2,4,3),(1,2,3),(0,0,0)])
        degree=5
        got,_=_factored_counts(groups,target,q,degree,ProofStorage(None))
        current={(0,(0,0,0)):1}
        for cat,k in groups.items():
            for _ in range(k):
                out=Counter()
                for (length,x),w in current.items():
                    local={x:w}
                    for l in range(degree-length+1):
                        for y,v in local.items():out[length+l,y]+=v
                        nxt=Counter()
                        for y,v in local.items():
                            for d in cat:nxt[tuple((i+j)%q for i,j in zip(y,d))]+=v
                        local=nxt
                current=out
        assert got==tuple(current.get((d,target),0) for d in range(degree+1))


def test_public_counted_modular_window_without_output_deadline(tmp_path):
    from multigpubfs import open_session
    q=12;r=12;div=[2,2]+[1]*(r-2)
    A=[[int(i==j) for j in range(r)] for i in range(r)];A[0][1]=1
    g=graph_affine(q,div,[(tuple(map(tuple,A)),(2,)+(0,)*(r-1))])
    target=g.successor(g.successor(g.start,r-2),r-1)
    with open_session(gpus=1,output_root=tmp_path) as s:
        result=s.solve(g,targets=[target],goal_mode="window",extra_steps=2,max_paths=1)
    assert result.report["backend"]=="analytic_modular_affine_normal_window"
    assert result.report["exact_window_word_count"]==2
    assert result.report["commuting_window_lengths"]==[
        {"length":2,"count":2},{"length":3,"count":0},{"length":4,"count":0}]
    assert result.report["status"]=="INCOMPLETE"
    assert len(list(result.iter_paths()))==1


def test_large_modular_factor_count_independent_oracle():
    from math import factorial,comb
    q=3;r=18;k=10
    A=[[int(i==j) for j in range(r)] for i in range(r)];A[0][1]=1
    g=graph_affine(q,[1]*r,[(tuple(map(tuple,A)),(1,)+(0,)*(r-1))])
    target=g.start
    for label in range(2,2+k):target=g.successor(target,label)
    chart=compile_modular_affine_chart(g,lambda:None)
    got,_=count_modular_normal_words(chart,[(0,target)],k+2,lambda:None,require_gain=True)
    want=[0]*k;current={(0,0):1}
    # At most two extra letters cannot complete another modulo-three
    # circuit on any independent axis. The remaining letters act within
    # first two coordinates, whose exact local DP is independent.
    for e in range(3):
        want.append(comb(k+e,k)*factorial(k)*current.get((0,0),0))
        child=Counter()
        for (a,b),w in current.items():
            for z in [((a+1)%q,b),(a,(b+1)%q),((a+b+1)%q,b)]:child[z]+=w
        current=child
    assert got==tuple(want)
