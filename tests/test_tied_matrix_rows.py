import json,random
from types import SimpleNamespace
import pytest

from multigpubfs.graph_definition import GraphDefinition,wrap_i64,I64_MAX
from multigpubfs.tied_matrix_rows import compile_tied_matrix_graph,restore_tied_matrix_graph
from multigpubfs.traversal_coordinates import compile_traversal_coordinates,restore_traversal_result
from tests.test_traversal_coordinates import _write_native


def _fixture(seed,word=False,n=9,columns=4):
    rng=random.Random(seed)
    row_map=[i%3-1 for i in range(n)]
    rng.shuffle(row_map)
    classes={i:[j for j,k in enumerate(row_map) if k==i] for i in (-1,0,1)}
    column_map=[j%2 for j in range(columns)]
    rng.shuffle(column_map)
    root=[(0 if i<0 else (1+(i+j)%2)) for i in row_map for j in column_map]
    ops=[([0,1,1,0],0 if word else 3),([1,1,0,1],5),([0,0,1,0],4)]
    matrices=[]
    for base,mod in ops:
        a=[]
        for block in row_map:
            row=[0]*n
            for x in classes[-1]:row[x]=rng.randrange(-5,6) # entirely zero inputs
            for source in (0,1):
                coords=classes[source]
                target=0 if block<0 else base[2*block+source]
                # For all-positive canonical small moduli, the aggregate
                # may differ by a multiple of the label-local modulus.
                if not word:target+=mod*rng.randrange(-3,4)
                for j in coords[:-1]:
                    row[j]=rng.randrange(-5,6) if not word else rng.choice([I64_MAX,-I64_MAX,rng.randrange(-5,6)])
                row[coords[-1]]=wrap_i64(target-sum(row[j] for j in coords[:-1]))
            a.extend(row)
        matrices.append((a,mod))
    return GraphDefinition.matrix(n,columns,matrices+[matrices[0]],root,
                                generator_names=["swap","shear","drop","duplicate"])


@pytest.mark.parametrize("word",[False,True])
def test_mixed_modulus_row_and_column_partition_all_edges(word):
    for seed in range(100):
        g=_fixture(seed,word)
        plan=compile_tied_matrix_graph(g)
        assert plan is not None and plan.graph.state_elements==4
        assert plan.graph.generator_names==g.generator_names
        before=g.exact_layers(1000);after=plan.graph.exact_layers(1000)
        assert [set(map(tuple,l)) for l in before]==[{tuple(plan.decode(x)) for x in l} for l in after]
        for layer in before:
            for row in layer:
                x=plan.encode(row)
                for label in range(g.generator_count):
                    assert plan.graph.successor(x,label)==plan.encode(g.successor(row,label))
        restored=restore_tied_matrix_graph(g,json.loads(json.dumps(plan.proof())))
        assert restored is not None and restored.proof()==plan.proof()


def test_odd_modular_equality_does_not_ignore_exceptional_wrapped_root():
    # Both rows are initially equal and their coefficients agree mod 3.
    # But the first signed wrap changes the actual residue in the second.
    g=GraphDefinition.matrix(3,1,[([0,0,0,3,0,0,0,0,0],3),
                                  ([1,0,0,0,1,0,0,0,0],5)],
                             [I64_MAX,I64_MAX,0])
    child=g.successor(g.start,0)
    assert child[0]!=child[1]
    p=compile_tied_matrix_graph(g)
    assert p is not None and p.row_map[0]!=p.row_map[1]
    assert p.graph.state_elements==2
    assert [set(map(tuple,l)) for l in g.exact_layers(20)]==[
        {tuple(p.decode(x)) for x in l} for l in p.graph.exact_layers(20)]
    proof=p.proof();proof["row_map"][1]=proof["row_map"][0]
    assert restore_tied_matrix_graph(g,proof) is None


def test_power_two_equality_and_zero_removal_with_word_label():
    # Coefficients differ by 4, yet the label wraps before reduction mod 4;
    # this commutes even for a full signed-word input.
    g=GraphDefinition.matrix(3,1,[([1,0,0,5,0,9,0,0,4],4),
                                  ([1,0,0,0,1,0,0,0,1],0)],
                             [I64_MAX,I64_MAX,0])
    p=compile_tied_matrix_graph(g)
    assert p is not None and p.graph.state_elements==1
    assert [set(map(tuple,l)) for l in g.exact_layers(20)]==[
        {tuple(p.decode(x)) for x in l} for l in p.graph.exact_layers(20)]


def test_mixed_modulus_archive_and_selector(tmp_path,monkeypatch):
    from multigpubfs.traversal_receipt import (
        write_analytic_state_archive,write_state_archive,iter_archived_states,_column_graph,
    )
    g=_fixture(4,word=True,n=18,columns=6)
    native,proof=compile_traversal_coordinates(g,preset="maxmemory",env={},save_all_states=True)
    assert proof["kind"]=="matrix-tied-rows-v1" and native.state_elements==4
    layers=native.exact_layers(1000);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(
        tmp_path,native,SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),
        sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    result=restore_traversal_result(g,native,tmp_path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(result["state_archive"]))
    assert archive["storage"]["state_width"]==4
    monkeypatch.setattr("multigpubfs.tied_matrix_rows.compile_tied_matrix_graph",
                        lambda *_a,**_kw:pytest.fail("archive reran search"))
    for d,layer in enumerate(g.exact_layers(1000)):
        assert sorted(iter_archived_states(tmp_path,archive,d))==sorted(map(tuple,layer))
    archive["coordinates"]["row_map"][0]=-1 if proof["row_map"][0]>=0 else 0
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        _column_graph(g,archive)


def test_refinement_splits_initial_collisions_by_future_labels():
    g=GraphDefinition.matrix(3,1,[([1,0,0,0,1,0,1,0,0],5),
                                  ([0,0,0,0,1,0,0,0,1],3)],[1,1,1])
    assert compile_tied_matrix_graph(g) is None
    assert compile_tied_matrix_graph(_fixture(3),deadline=0) is None


def test_aggregate_cancellation_certifies_odd_modulus_even_with_huge_coefficients():
    # No-wrap is false on the original full independent row box, but
    # the actual tied row sums are 0 and 3 on the canonical output domain.
    a=[I64_MAX,-I64_MAX,0,I64_MAX,-I64_MAX+3,0,0,0,0]
    b=[1,0,0,0,1,0,0,0,1]
    g=GraphDefinition.matrix(3,1,[(a,3),(b,5)],[1,1,0])
    from multigpubfs.incoming_credit import _no_wrap
    assert not _no_wrap(a,3,5)
    p=compile_tied_matrix_graph(g)
    assert p is not None and p.graph.state_elements==1
    assert p.row_map[0]==p.row_map[1] and p.row_map[2]==-1
    assert [set(map(tuple,l)) for l in g.exact_layers(20)]==[
        {tuple(p.decode(x)) for x in l} for l in p.graph.exact_layers(20)]


def test_partition_derived_resource_floor():
    g=_fixture(11,word=False,n=24,columns=6)
    plan=compile_tied_matrix_graph(g,maximum_elements=4,maximum_terms=8)
    assert plan is not None and plan.graph.state_elements==4
    assert compile_tied_matrix_graph(g,maximum_elements=3) is None
    assert compile_tied_matrix_graph(g,maximum_terms=7) is None
