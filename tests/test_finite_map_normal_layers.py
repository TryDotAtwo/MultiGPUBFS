from collections import deque
from itertools import product
from multigpubfs.finite_map_normal_layers import compile_finite_map_normal_layers


def test_arbitrary_finite_factor_normal_form():
    # Nonlinear state coding (an arbitrary local permutation) changes
    # representation only. Shared conjugates commute in this action.
    q=3
    physical=list(product(range(q),repeat=2))
    relabel=(0,5,3,8,2,7,4,1,6)
    rows=tuple(physical[i] for i in relabel);index={x:i for i,x in enumerate(rows)}
    def move(f):return tuple(index[f(x,y)] for x,y in rows)
    P=move(lambda x,y:((x+1)%q,y));Q=move(lambda x,y:(x,(y+1)%q))
    S=move(lambda x,y:((x+y+1)%q,y))
    factors=4;I=tuple(range(len(rows)))
    shared=(tuple(S for _ in range(factors)),)
    private=tuple((P,Q) for _ in range(factors))
    plan=compile_finite_map_normal_layers((rows,)*factors,private,shared,lambda:None)
    assert plan is not None
    labels=[]
    for i in range(factors):
        for p in (P,Q):labels.append(tuple(p if j==i else I for j in range(factors)))
    labels+=list(shared)
    root=(0,)*factors;seen={root};front={root};layers=[]
    while front:
        layers.append({tuple(v for i,x in enumerate(state) for v in rows[x]) for state in front})
        child={tuple(g[i][x] for i,x in enumerate(state)) for state in front for g in labels}-seen
        seen|=child;front=child
    assert plan.layer_sizes()==tuple(map(len,layers))
    for d,layer in enumerate(layers):assert set(plan.iter_layer_states(d))==layer


def test_noncommuting_conjugates_decline():
    # Shared map conjugates the literal swap into an overlapping swap.
    rows=((0,),(1,),(2,));P=(1,0,2);S=(1,2,0)
    # Many independent private roots make the orbit lower bound big
    # enough that commutation, not the structural size gate, declines.
    assert compile_finite_map_normal_layers((rows,)*8,((P,),)*8,((S,)*8,),lambda:None) is None


def test_multiple_distinct_shared_permutations():
    rows=((0,),(1,),(2,));I=(0,1,2);P=(1,2,0);R=(0,2,1)
    n=6
    shared=(tuple(R if i<4 else I for i in range(n)),
            tuple(R if i>=2 else I for i in range(n)))
    plan=compile_finite_map_normal_layers((rows,)*n,((P,),)*n,shared,lambda:None)
    assert plan is not None and plan.facts["shared_group_elements"]==4
    labels=[tuple(P if j==i else I for j in range(n)) for i in range(n)]+list(shared)
    root=(0,)*n;seen={root};front={root};layers=[]
    while front:
        layers.append(front)
        child={tuple(g[i][x] for i,x in enumerate(s)) for s in front for g in labels}-seen
        seen|=child;front=child
    assert plan.layer_sizes()==tuple(map(len,layers))
    for d,x in enumerate(layers):assert set(plan.iter_layer_states(d))==x
    bad=((0,0,2),)*n
    assert compile_finite_map_normal_layers((rows,)*n,((P,),)*n,(bad,),lambda:None) is None
