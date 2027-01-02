from collections import Counter
from itertools import product
import random
import pytest
from multigpubfs.fitting_shared_paths import compile_fitting_shared_paths
from test_fitting_coupled_product import shared_graph,reflection_graph
from test_affine_action_product import dense_affine


def exact_distances(graph,limit):
    return {tuple(s):d for d,layer in enumerate(graph.exact_layers(limit)) for s in layer}

def replay(graph,word):
    state=graph.start
    for g in word:state=graph.successor(state,g)
    return tuple(state)


@pytest.mark.parametrize("q",[3,4,5,6,8,12])
def test_shared_nearest_exact_for_every_target(q):
    graph=shared_graph(q);dist=exact_distances(graph,q*q)
    for target in product(range(q),repeat=2):
        state=(*target,1)
        proof=compile_fitting_shared_paths(graph,[(7,state)])
        assert proof is not None
        if state not in dist:assert proof.witness is None
        else:
            d,i,t,w=proof.witness
            assert d==len(w)==dist[state] and i==7 and replay(graph,w)==t==state


def alias_graph(q):
    n=2;eye=[[1,0],[0,1]]
    labels=[(eye,[1,0]),(eye,[0,1]),([[0,0],[0,-1]],[1,1])]
    labels.extend([labels[0],labels[2],(eye,[0,0])])
    return dense_affine(q,n,labels)


@pytest.mark.parametrize("q",[4,6])
def test_exact_labelled_windows_aliases_loops_singular(q):
    graph=alias_graph(q);dist=exact_distances(graph,q*q)
    targets=[(1,tuple(graph.start)),(4,replay(graph,[0,2])),(7,replay(graph,[2,1])),
             (9,(0,0,0))]
    plan=compile_fitting_shared_paths(graph,targets,extra=4)
    assert plan is not None
    d=plan.proof.witness[0];assert d==0
    expected=Counter()
    for length in range(5):
        for word in product(range(graph.generator_count),repeat=length):
            t=replay(graph,word)
            for idx,state in targets:
                if t==state:expected[idx,word]+=1
    actual=Counter((idx,word) for length in range(5)
                   for word,idx in plan.candidates(length,lambda:None))
    assert actual==expected


def test_shared_target_unreachable_despite_local_reachability():
    # Both labels reset x to a fixed nonzero value and increment y,
    # or reset y and increment x. Their local hulls need not imply
    # every Cartesian target is reachable.
    q=4;n=2
    labels=[([[0,0],[0,1]],[1,1]),([[1,0],[0,0]],[1,1])]
    graph=dense_affine(q,n,labels);dist=exact_distances(graph,q*q)
    for x,y in product(range(q),repeat=2):
        state=(x,y,1)
        proof=compile_fitting_shared_paths(graph,[(0,state)])
        assert proof is not None
        assert (proof.witness is not None)==(state in dist)
        if state in dist:assert proof.witness[0]==dist[state]

def test_public_nearest_and_complete_window(tmp_path):
    pytest.importorskip("pyarrow")
    from multigpubfs.api import open_session
    graph=alias_graph(6)
    targets=[replay(graph,[2,1]),replay(graph,[0,0]),(0,0,0)]
    exact=exact_distances(graph,36);minimum=min(exact[t] for t in targets if t in exact)
    expected=Counter()
    for length in range(minimum,minimum+3):
        for word in product(range(graph.generator_count),repeat=length):
            state=replay(graph,word)
            if state in targets:expected[targets.index(state),word]+=1
    with open_session(gpus=1,output_root=tmp_path) as session:
        near=session.solve(graph,targets=targets)
        win=session.solve(graph,targets=targets,goal_mode="window",extra_steps=2)
    assert near.report["backend"]=="analytic_fitting_shared_path"
    assert win.report["backend"]=="analytic_fitting_shared_window"
    assert near.report["d_min"]==win.report["d_min"]==minimum
    records=lambda r:Counter((row["target_index"],tuple(row["generator_ids"])) for row in r.iter_paths())
    assert sum(records(near).values())==1 and records(near)<=expected
    assert records(win)==expected


def test_large_hidden_reflection_exact_nearest_public(tmp_path):
    from multigpubfs.api import open_session
    from time import perf_counter
    q,n=7,24;graph=reflection_graph(q,n)
    # Build target in hidden coordinates by actual generator labels,
    # not by the compiler's chart. Distance lower+upper independently.
    values=tuple((i*3+2)%q for i in range(n))
    word=tuple(i for i,x in enumerate(values) for _ in range(x))
    target=replay(graph,word);minimum=min(sum(values),1+sum(min(x,q-x) for x in values))
    began=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as session:r=session.solve(graph,targets=[target])
    elapsed=perf_counter()-began
    assert r.report["backend"]=="analytic_fitting_shared_path"
    assert r.report["d_min"]==minimum
    row=next(r.iter_paths());assert replay(graph,row["generator_ids"])==target
    print("CPU nearest full API",elapsed,"distance",minimum,"profiles",r.report["shared_forward_profiles"])

def test_random_general_finite_maps_profile_and_reverse_oracle():
    from collections import deque
    from types import SimpleNamespace
    from multigpubfs.fitting_shared_paths import _Alphabet,_nearest_profiles,_suffix_profiles
    from multigpubfs.structural_storage import ProofStorage
    rng=random.Random(712889)
    for _ in range(100):
        widths=tuple(rng.randrange(2,4) for _ in range(rng.randrange(2,4)))
        maps=[]
        for i,n in enumerate(widths):
            identity=tuple(range(n));local=[]
            # At least one private label per factor plus two arbitrary
            # shared maps, some singular and some identities.
            for j in range(len(widths)):
                local.append(tuple(rng.randrange(n) for _ in range(n)) if i==j else identity)
            local.extend(tuple(rng.randrange(n) for _ in range(n)) for _ in range(2))
            local.append(identity)
            maps.append(tuple(local))
        model=SimpleNamespace(states=tuple(tuple((i,) for i in range(n)) for n in widths),maps=maps)
        alphabet=_Alphabet.from_model(model,ProofStorage(None),need_reverse=True)
        if alphabet is None:continue
        states=tuple(product(*(range(n) for n in widths)));root=(0,)*len(widths)
        def successors(s):
            return [tuple(m[x] for m,x in zip(move,s)) for move in alphabet.moves]
        def distances(seed,reverse=False):
            dist={seed:0};pending=deque([seed])
            while pending:
                state=pending.popleft()
                children=[s for s in states if state in successors(s)] if reverse else successors(state)
                for child in children:
                    if child not in dist:dist[child]=dist[state]+1;pending.append(child)
            return dist
        direct=distances(root)
        # A single multi-target query with varied indices and possible ties.
        targets=rng.sample(list(states),min(4,len(states)))
        eligible=tuple((i,c,c) for i,c in enumerate(targets))
        best,_=_nearest_profiles(alphabet,eligible,ProofStorage(None))
        expected=min(((direct[c],i,c) for i,c in enumerate(targets) if c in direct),default=None)
        assert (None if best is None else best[:3])==expected
        if best is not None:
            labelmap={g:m for m,a in zip(alphabet.moves,alphabet.aliases) for g in a}
            state=root
            for g in best[3]:state=tuple(m[x] for m,x in zip(labelmap[g],state))
            assert state==best[2] and len(best[3])==best[0]
        t=rng.choice(states);bound=rng.randrange(1,len(states)+1)
        reverse=distances(t,True)
        suffix=_suffix_profiles(alphabet,t,bound,ProofStorage(None))
        for state in states:
            for remaining in range(bound+1):
                assert suffix.feasible(state,remaining,lambda:None)==(reverse.get(state,bound+1)<=remaining)


def test_nonunit_projected_target_and_window_budget(tmp_path):
    from test_residue_column_product import expanded
    from multigpubfs import GraphDefinition
    from multigpubfs.api import open_session
    base=alias_graph(12)
    scales=(4,8,6,0);cols=len(scales)
    moves=[(g["matrix"],g["modulo"]) for g in base._data["action"]["generators"]]
    graph=GraphDefinition.matrix(3,cols,moves,[x*a%12 for x in base.start for a in scales])
    target=replay(graph,[2,1]);invalid=list(target);invalid[1]=(invalid[1]+1)%12
    plan=compile_fitting_shared_paths(graph,[(0,tuple(invalid)),(1,target)],extra=2)
    assert plan is not None and plan.proof.witness[1]==1
    assert replay(graph,plan.proof.witness[3])==target
    with open_session(gpus=1,output_root=tmp_path) as session:
        r=session.solve(graph,targets=[tuple(invalid),target],goal_mode="window",extra_steps=3,max_paths=1)
    assert r.report["backend"]=="analytic_fitting_shared_window"
    assert sum(1 for _ in r.iter_paths())==1
    assert r.report["status"]=="INCOMPLETE"

def test_large_shared_window_first_row_without_global_closure(tmp_path):
    from multigpubfs.api import open_session
    from time import perf_counter
    q,n=7,24;graph=reflection_graph(q,n)
    values=tuple((i*3+2)%q for i in range(n))
    target=replay(graph,tuple(i for i,x in enumerate(values) for _ in range(x)))
    minimum=min(sum(values),1+sum(min(x,q-x) for x in values))
    began=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as session:
        result=session.solve(graph,targets=[target],goal_mode="window",extra_steps=1,max_paths=1)
    elapsed=perf_counter()-began
    assert result.report["backend"]=="analytic_fitting_shared_window"
    assert result.report["d_min"]==minimum and result.report["status"]=="INCOMPLETE"
    rows=list(result.iter_paths())
    assert len(rows)==1 and replay(graph,rows[0]["generator_ids"])==target
    print("CPU window first-row full API",elapsed,"minimum",minimum,"reverse profiles",result.report["shared_window_reverse_profiles"])
