from collections import deque
from copy import deepcopy
from itertools import product
from math import prod
import random

from multigpubfs.finite_domain_control import certify_control
from multigpubfs.finite_domain_coordinates import _Lease, compile_finite_domain_graph, restore_finite_domain_graph
from multigpubfs.structural_storage import ProofStorage
from test_finite_domain_polynomial import or_blocks


def certificate(sizes, actions, work=100000):
    domains=[tuple(range(k)) for k in sizes]
    rules=[];tables=[];by_target=[[] for _ in domains]
    for label,rows in enumerate(actions):
        for i,(sources,table) in enumerate(rows):
            by_target[i].append(len(rules))
            rules.append((label,i,sources,(),0));tables.append(table)
    return certify_control(domains,rules,tables,by_target,
                           _Lease(work,100000,ProofStorage(lambda:None)),len(actions))


def distances(sizes,actions,root=None):
    root=(0,)*len(sizes) if root is None else root
    seen={root:0};q=deque([root])
    while q:
        v=q.popleft()
        for rows in actions:
            x=tuple(t[tuple(v[j] for j in src)] for src,t in rows)
            if x not in seen:seen[x]=seen[v]+1;q.append(x)
    return seen


def exact(sizes,actions):
    return len(distances(sizes,actions))


def test_shared_input_does_not_become_two_independent_outputs():
    identity=lambda i:((i,),{(0,):0,(1,):1})
    toggle=((0,),{(0,):1,(1,):0})
    actions=[
        [toggle,identity(1),identity(2)],
        [((),{():0}),identity(0),identity(0)],
    ]
    p=certificate([2,2,2],actions)
    assert p["lower_bound"]==2 and p["promotions"]==[]
    assert exact([2,2,2],actions)==4


def test_iterative_promotions_and_old_control_restoration():
    identity=lambda i:((i,),{(0,):0,(1,):1})
    toggle=((0,),{(0,):1,(1,):0})
    actions=[
        [toggle,identity(1),identity(2)],
        [((),{():0}),identity(0),identity(2)],
        [identity(0),((),{():0}),identity(1)],
    ]
    p=certificate([2,2,2],actions)
    assert p["lower_bound"]==exact([2,2,2],actions)==8
    assert p["fibre_diameter_bound"]==7
    assert [step[0] for step in p["promotions"]]==[1,2]
    assert certificate([2,2,2],actions,work=0) is None


def test_general_finite_actions_against_independent_explicit_orbits():
    rng=random.Random(20270102);full=partial=0
    for seed in range(400):
        n=2+seed%3;sizes=[2+(seed+i)%2 for i in range(n)]
        actions=[]
        for label in range(n+2):
            rows=[]
            for i in range(n):
                if label<n and i!=label:
                    sources=(i,);table={(a,):a for a in range(sizes[i])}
                elif label<n and seed%3!=0:
                    sources=(i,);table={(a,):(a+1)%sizes[i] for a in range(sizes[i])}
                else:
                    sources=tuple(j for j in range(n) if rng.random()<.65)
                    table={p:rng.randrange(sizes[i]) for p in product(*(range(sizes[j]) for j in sources))}
                rows.append((sources,table))
            actions.append(rows)
        cert=certificate(sizes,actions)
        count=exact(sizes,actions)
        assert cert["lower_bound"]<=count<=prod(sizes)
        if cert["lower_bound"]==prod(sizes):
            full+=1;assert count==cert["lower_bound"]
            for root in product(*(range(k) for k in sizes)):
                layers=distances(sizes,actions,root)
                assert len(layers)==count
                assert max(layers.values())<=cert["fibre_diameter_bound"]
        elif cert["lower_bound"]>1:partial+=1
    assert full and partial


def test_real_mixed_moduli_and_receipt_tampering():
    g=or_blocks(4);p=compile_finite_domain_graph(g)
    assert p.proof()["reachable_states"]==sum(map(len,g.exact_layers(4096)))==4096
    good=p.proof()
    assert restore_finite_domain_graph(g,good).proof()==good
    bad=deepcopy(good);bad["control"]["promotions"][0][2][0][2]+=1
    assert restore_finite_domain_graph(g,bad) is None
    # Legacy receipts without the new independent proof remain valid.
    legacy=deepcopy(good);legacy.pop("control");legacy.pop("reachable_states");legacy.pop("diameter_bound")
    legacy["reachable_lower_bound"]=p.prime**p.translation_rank
    assert restore_finite_domain_graph(g,legacy).proof()==legacy


def test_ordinary_selector_propagates_exact_count_to_baseline():
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates
    g=or_blocks(22);pending=[];bounds={}
    native,proof=compile_traversal_coordinates(g,preset="maxmemory",env={},
        deferred_projection=pending,orbit_bounds=bounds)
    assert pending and pending[0][1]["reachable_states"]==1<<66
    assert bounds==dict(graph_digest=native.digest(),certified_reachable_states=1<<66,certified_diameter_bound=89)
