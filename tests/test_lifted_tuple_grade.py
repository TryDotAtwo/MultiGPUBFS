from itertools import product
from math import gcd
from random import Random
from collections import deque

from multigpubfs.lifted_tuple_grade import compile_lifted_tuple_grade
from multigpubfs.structural_storage import ProofStorage
from multigpubfs.rolling_graded_permutation import rolling_reference


def exact(sizes,moves):
    root=(0,)*len(sizes);dist={root:0};queue=deque([root]);steps={}
    while queue:
        u=queue.popleft()
        for j,a in enumerate(moves):
            v=tuple(row[x] for row,x in zip(a,u));steps[u,j]=v
            if v not in dist:dist[v]=dist[u]+1;queue.append(v)
    active=[j for j in range(len(moves)) if any(steps[u,j]!=u for u in dist)]
    period=0
    for u in dist:
        for j in active:period=gcd(period,dist[u]+1-dist[steps[u,j]])
    return dist,active,period,steps


def check(sizes,moves):
    dist,active,period,steps=exact(sizes,moves)
    receipt={}
    # This is a test resource budget, not a production selection rule.
    g=compile_lifted_tuple_grade(sizes,moves,ProofStorage(lambda:None),lease=10**7,receipt=receipt)
    if period<=1:
        assert g is None
        assert receipt["period"]==1 if active else receipt["status"]=="TRIVIAL_ROOT_ORBIT"
        return 0,0
    assert g and g.period==period and g.domain==len(dist) and g.labels==tuple(active)
    assert g.history>=1
    ids={u:i for i,u in enumerate(dist)}
    grades=[dist[u]%period for u in dist]
    neighbors=[[ids[steps[u,j]] for j in active] for u in dist]
    layers=rolling_reference(neighbors,grades,0,period,max(g.return_bounds))
    expect=[{i for u,i in ids.items() if dist[u]==d} for d in range(max(dist.values())+1)]
    assert layers==expect
    witnessed=set()
    for u,d in dist.items():
        digits=g.encode(u)
        assert digits is not None and g.decode(digits)==u
        key=g.grade_rank(digits)
        assert key[0]==d%period and g.unrank(*key)==digits
        assert key not in witnessed;witnessed.add(key)
        for k,j in enumerate(active):
            v=steps[u,j];assert g.apply_inverse(v,k)==u
    assert len(witnessed)==len(dist)
    return 1,len(dist)


def test_generic_lifted_orbit_grade_and_class_rank():
    rng=Random(731294);nontrivial=states=0
    for f in range(1,5):
        for _ in range(60):
            sizes=tuple(rng.randrange(2,7) for _ in range(f))
            moves=[tuple(tuple(rng.sample(range(s),s)) for s in sizes) for _ in range(rng.randrange(1,5))]
            a,b=check(sizes,moves);nontrivial+=a;states+=b
    assert nontrivial>20 and states>100


def test_nonparity_and_actual_identity_restriction():
    # Distinct tuple action whose grade is three; two independent local
    # cycles with unrelated sizes give a correlated physical orbit.
    a=((1,2,0),(1,2,3,4,5,0));moves=[a]
    assert check((3,6),moves)==(1,6)
    # Label is nominally nonidentity but fixes the actual projection.
    inactive=((0,1,2),(0,1,2,3,5,4))
    a=((1,2,0),(1,2,3,0,4,5))
    assert check((3,6),[a,inactive])==(1,12)


def test_budget_refusal_not_no_grade():
    receipt={}
    g=compile_lifted_tuple_grade((3,),[((1,2,0),)],ProofStorage(lambda:None),lease=1,receipt=receipt)
    assert g is None and receipt["status"]=="DEFERRED" and receipt["period"] is None


def test_exact_inverse_transducer_matches_every_small_orbit_transition():
    from multigpubfs.lifted_tuple_grade import compile_graded_digit_machine
    rng=Random(275031);controls=edges=0
    for _ in range(100):
        sizes=tuple(rng.randrange(2,7) for _ in range(rng.randrange(1,5)))
        moves=[tuple(tuple(rng.sample(range(s),s)) for s in sizes) for _ in range(rng.randrange(1,4))]
        dist,active,period,steps=exact(sizes,moves)
        grade=compile_lifted_tuple_grade(sizes,moves,ProofStorage(lambda:None),lease=10**7)
        if grade is None:continue
        m=compile_graded_digit_machine(grade,ProofStorage(lambda:None),lease=10**7)
        assert m is not None and m.native_payload()
        for u in dist:
            du=grade.encode(u);_,ru=grade.grade_rank(du)
            for k,j in enumerate(active):
                v=steps[u,j];dv=grade.encode(v);gv,rv=grade.grade_rank(dv)
                assert m.predecessor(dv,k)==du
                assert m.predecessor_rank(gv,rv,k)==ru
                edges+=1
        controls+=1
    assert controls>10 and edges>100


def test_general_permutation_source_chart_repeated_roots_and_distinct():
    from multigpubfs import GraphDefinition
    from multigpubfs.lifted_tuple_grade import compile_permutation_grade,compile_graded_digit_machine
    rng=Random(21994);certified=0
    for n in range(3,7):
        for _ in range(25):
            rows=[rng.sample(range(n),n) for _ in range(rng.randrange(1,4))]
            root=[rng.randrange(n) for _ in range(n)]
            graph=GraphDefinition.permutation(rows,root)
            d={tuple(root):0};todo=[tuple(root)];steps={}
            for u in todo:
                for j,a in enumerate(rows):
                    v=tuple(u[i] for i in a);steps[u,j]=v
                    if v not in d:d[v]=d[u]+1;todo.append(v)
            active=[j for j in range(len(rows)) if any(steps[u,j]!=u for u in d)]
            period=0
            for u in d:
                for j in active:period=gcd(period,d[u]+1-d[steps[u,j]])
            receipt={}
            chart=compile_permutation_grade(graph,ProofStorage(lambda:None),lease=10**7,receipt=receipt)
            if period<=1:
                assert chart is None
                continue
            assert chart and chart.grade.period==period and chart.grade.domain==len(d)
            machine=compile_graded_digit_machine(chart.grade,ProofStorage(lambda:None),lease=10**7)
            assert machine
            for u in d:
                digits=chart.encode(u);assert chart.decode(digits)==u
                assert chart.grade.grade_rank(digits)[0]==d[u]%period
                for k,j in enumerate(active):assert machine.predecessor(chart.encode(steps[u,j]),k)==digits
            certified+=1
    assert certified>10


def test_large_correlated_permutation_grade_without_global_enumeration():
    from multigpubfs import GraphDefinition
    from multigpubfs.lifted_tuple_grade import compile_permutation_grade,compile_graded_digit_machine
    actions=([1,2,0,3],[3,0,2,1])
    # Independently check the local orbit and grade before using the
    # product identity; each global label acts on exactly one block.
    local={(0,1,2,3):0};todo=list(local)
    for u in todo:
        for a in actions:
            v=tuple(u[i] for i in a)
            if v not in local:local[v]=local[u]+1;todo.append(v)
    assert len(local)==12
    assert all((local[tuple(u[i] for i in a)]-local[u])%3==1 for u in local for a in actions)
    blocks=8;n=4*blocks;rows=[]
    for b in range(blocks):
        for action in actions:
            row=list(range(n));row[4*b:4*b+4]=[4*b+x for x in action];rows.append(row)
    graph=GraphDefinition.permutation(rows,list(range(n)))
    receipt={};chart=compile_permutation_grade(graph,ProofStorage(lambda:None),lease=10**8,receipt=receipt)
    assert chart and chart.grade.period==3 and chart.grade.history==1 and chart.grade.domain==12**blocks
    machine=compile_graded_digit_machine(chart.grade,ProofStorage(lambda:None),lease=10**8)
    assert machine and len(machine.edges)<chart.grade.domain
    rng=Random(613)
    for _ in range(100):
        state=tuple(4*b+x for b in range(blocks) for x in rng.choice(todo))
        digits=chart.encode(state);assert chart.decode(digits)==state
        for label,row in enumerate(rows):
            target=tuple(state[i] for i in row)
            assert machine.predecessor(chart.encode(target),label)==digits
