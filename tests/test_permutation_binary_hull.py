from itertools import product
from random import Random
import pytest
from multigpubfs import GraphDefinition
from multigpubfs.permutation_binary_hull import compile_permutation_binary_hull,restore_permutation_binary_hull


def truth_table_graph(d,blocks=1,*,symbols=(0,1),shared=True):
    # Actual position permutations induced by invertible GF(2) maps on
    # the evaluation points. Coefficient action is their transpose.
    width=1<<(d+1);n=width*blocks
    labels=[]
    for block in range(blocks):
        for j in range(d):
            # f_z(x) = sum z_j x_j + anchor; anchor += x_j.
            move=list(range(n));base=block*width
            for x in range(width):move[base+x]=base+(x^(((x>>j)&1)<<d))
            labels.append(move)
    if shared:
        move=list(range(n))
        for b in range(blocks):
            base=b*width
            for x in range(width):
                # An order-3 linear part on the first two coefficient
                # bits plus a nonzero bias, mixed with order-2 translations.
                x0=x&1;x1=(x>>1)&1
                y=(x&~3)|x1|((x0^x1)<<1)
                y^=x0<<d
                move[base+x]=base+y
        labels.append(move)
    root=[symbols[(x>>d)&1] for _ in range(blocks) for x in range(width)]
    return GraphDefinition.permutation(labels,root)


def test_mixed_period_permutation_exact_hull_and_all_labels():
    graph=truth_table_graph(6,symbols=(-1000,7000))
    from multigpubfs.physical_coordinates import compile_projected_orbit_graph
    assert compile_projected_orbit_graph(graph) is None
    plan=compile_permutation_binary_hull(graph)
    assert plan is not None and plan.bits==6 and plan.graph.state_elements==7
    assert plan.full_orbit and plan.lower_bound==64
    physical=graph.exact_layers(64);native=plan.graph.exact_layers(64)
    assert tuple(map(len,physical))==tuple(map(len,native))
    for d,rows in enumerate(physical):
        assert {tuple(plan.decode(row)) for row in native[d]}==set(map(tuple,rows))
        for row in rows:
            z=plan.encode(row);assert plan.decode(z)==list(row)
            for label in range(graph.generator_count):
                assert plan.decode(plan.graph.successor(z,label))==graph.successor(row,label)
    replay=restore_permutation_binary_hull(graph,plan.proof())
    assert replay is not None and replay.graph.digest()==plan.graph.digest()
    damaged=plan.proof();damaged["generation_witnesses"][0]=[0,0]
    assert restore_permutation_binary_hull(graph,damaged) is None
    damaged=plan.proof();damaged["columns"][0][0]="0"
    assert restore_permutation_binary_hull(graph,damaged) is None


def test_nonfull_hull_not_declared_reachable():
    # The permutation action on two equal-colored independent pairs is
    # not a translation-only orbit after a shared swap, but a 3-cycle
    # on three positions has three actual states in a 4-element hull.
    graph=GraphDefinition.permutation([[1,2,0,3,4,5]], [0,1,0,9,9,9])
    plan=compile_permutation_binary_hull(graph)
    assert plan is not None and plan.bits==2 and not plan.full_orbit
    assert plan.lower_bound==3 and plan.hull_size==4
    assert sum(map(len,plan.graph.exact_layers(4)))==3


def test_random_coloured_permutation_roundtrip():
    rng=Random(8207);admitted=0
    for _ in range(100):
        n=rng.randrange(5,10);symbols=(-3,10,999)
        root=[rng.choice(symbols) for _ in range(n)];moves=[]
        for _ in range(rng.randrange(1,4)):
            move=list(range(n));rng.shuffle(move);moves.append(move)
        graph=GraphDefinition.permutation(moves,root)
        plan=compile_permutation_binary_hull(graph)
        if plan is None:continue
        admitted+=1;states=graph.exact_layers(100000)
        assert plan.lower_bound<=sum(map(len,states))<=plan.hull_size
        for d,layer in enumerate(states):
            for row in layer:
                z=plan.encode(row);assert plan.decode(z)==list(row)
                for label in range(graph.generator_count):
                    assert plan.decode(plan.graph.successor(z,label))==graph.successor(row,label)
    assert admitted

def test_public_mixed_period_permutation_traversal_archive(tmp_path):
    pytest.importorskip("pyarrow")
    from multigpubfs.api import open_session
    graph=truth_table_graph(6,symbols=(-1000,7000))
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.traverse(graph,save_all_states=True)
    assert r.bfs_completed
    # The older exact coupled route remains preferred when sufficient.
    assert r.report["backend"]=="analytic_coupled_permutation"
    for d,states in enumerate(graph.exact_layers(64)):
        assert set(r.iter_states(d))==set(map(tuple,states))


def test_wide_truth_table_hull_has_exact_normal_translation_bound():
    graph=truth_table_graph(5,blocks=6)
    plan=compile_permutation_binary_hull(graph)
    assert plan and plan.bits==30 and plan.full_orbit
    assert plan.lower_bound==plan.hull_size==1<<30
    assert plan.graph.state_elements==31 and graph.state_elements==384

def test_projected_archive_revalidates_original_binary_witness(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from test_root_module_coordinates import _write_native
    from multigpubfs.traversal_coordinates import _FiniteDomainProof,restore_traversal_result
    from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states,_column_graph
    graph=truth_table_graph(4,symbols=(-1000,7000));chart=compile_permutation_binary_hull(graph)
    native=chart.graph;proof=_FiniteDomainProof(chart)
    layers=native.exact_layers(16);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(tmp_path,native,
        SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous);report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    result=restore_traversal_result(graph,native,tmp_path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(result["state_archive"]))
    monkeypatch.setattr("multigpubfs.permutation_binary_hull.compile_permutation_binary_hull",
        lambda *_a,**_kw:pytest.fail("archive replay ran proposal search"))
    for d,rows in enumerate(graph.exact_layers(16)):
        assert set(iter_archived_states(tmp_path,archive,d))==set(map(tuple,rows))
    archive["coordinates"]["generation_witnesses"][0]=[0,0]
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        _column_graph(graph,archive)

def test_native_path_projection_all_target_roots_and_reverse():
    from multigpubfs.path_coordinates import compile_native_path_coordinates,restore_path_state
    from multigpubfs.path_search import inverse_action
    graph=truth_table_graph(6,symbols=(-1000,7000));targets=[graph.successor(graph.start,0),graph.successor(graph.start,6)]
    for reverse in (False,True):
        native,roots,proof=compile_native_path_coordinates(graph,targets,deadline=None,byte_planes=True,bidirectional=reverse)
        assert proof["kind"]=="permutation-rooted-binary-span-v1"
        assert [restore_path_state(row,proof) for row in roots]==targets
        assert native.state_elements==7
        if reverse:assert inverse_action(native)
        for target,row in zip(targets,roots):
            for label in range(graph.generator_count):
                assert restore_path_state(native.successor(list(row),label),proof)==graph.successor(target,label)
    _,_,proof=compile_native_path_coordinates(graph,targets,deadline=None,byte_planes=True,bidirectional=False,allow_binary_hull=False)
    assert proof is None or proof["kind"]!="permutation-rooted-binary-span-v1"
    invalid=targets[0].copy();invalid[0]=999
    _,_,proof=compile_native_path_coordinates(graph,[*targets,invalid],deadline=None,byte_planes=True,bidirectional=False)
    assert proof is None or proof["kind"]!="permutation-rooted-binary-span-v1"
    # A wider coefficient catalogue can trade static memory against
    # row width. Do not guess a native path timing/capacity benefit.
    graph=truth_table_graph(5,blocks=6)
    _,_,proof=compile_native_path_coordinates(graph,[graph.start],deadline=None,byte_planes=True,bidirectional=False)
    assert proof is None or proof["kind"]!="permutation-rooted-binary-span-v1"

def test_public_binary_hull_path_target_indices_and_complete_window(tmp_path):
    from multigpubfs.api import open_session
    from collections import Counter
    graph=truth_table_graph(6,symbols=(-1000,7000))
    targets=[graph.successor(graph.start,0),graph.successor(graph.start,6)]
    # Off-hull target retains the public ID and cannot alias a valid root.
    invalid=targets[0].copy();invalid[0]=999
    targets.insert(0,invalid)
    expected=Counter()
    for length in (1,2,3):
        for word in product(range(graph.generator_count),repeat=length):
            state=graph.start
            for label in word:state=graph.successor(state,label)
            if state in targets:expected[targets.index(state),word]+=1
    with open_session(gpus=1,output_root=tmp_path) as s:
        nearest=s.solve(graph,targets=targets)
        window=s.solve(graph,targets=targets,goal_mode="window",extra_steps=2)
    for result in (nearest,window):
        assert result.report["d_min"]==1
        assert result.report["binary_permutation_hull"]["rank"]==6
    records=lambda r:Counter((row["target_index"],tuple(row["generator_ids"])) for row in r.iter_paths())
    assert records(nearest)<=expected and sum(records(nearest).values())==1
    assert records(window)==expected


def test_all_targets_outside_binary_hull_exact_exclusion(tmp_path):
    from multigpubfs.api import open_session
    graph=truth_table_graph(6);bad=graph.start.copy();bad[0]=9
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.solve(graph,targets=[bad])
    assert r.report["status"]=="UNREACHABLE"
    assert r.report["domain_exclusion"]["method"]=="CERTIFIED_BINARY_PERMUTATION_HULL"
