from copy import deepcopy
from multigpubfs import GraphDefinition
from multigpubfs.finite_domain_coordinates import compile_finite_domain_graph,restore_finite_domain_graph
from multigpubfs.traversal_coordinates import compile_traversal_coordinates,_FiniteDomainProof

def reflect(n,q=2147483647):
    return GraphDefinition.matrix(n,1,[([(-1 if i==axis else 1) if i==j else 0
        for i in range(n) for j in range(n)],q) for axis in range(n)],[1]*n)

def oracle(g,p,limit):
    layers=g.exact_layers(limit);native=p.graph.exact_layers(limit)
    assert len(layers)==len(native)
    for a,b in zip(layers,native,strict=True):
        assert sorted(p.decode(x) for x in b)==a
        for x in a:
            z=p.encode(x);assert p.decode(z)==x
            for label in range(g.generator_count):
                assert p.decode(p.graph.successor(z,label))==g.successor(x,label)

def test_finite_box_binary_index_recovers_large_modulus_and_no_scalar_rank():
    g=reflect(7);p=compile_finite_domain_graph(g)
    assert p and (p.prime,p.bits,p.hull_size)==(2,7,128)
    oracle(g,p,128)
    assert restore_finite_domain_graph(g,p.proof()).proof()==p.proof()
    bad=deepcopy(p.proof());bad["domains"][0]=[1,2]
    assert restore_finite_domain_graph(g,bad) is None
    bad=deepcopy(p.proof());bad["native_graph_sha256"]="0"*64
    assert restore_finite_domain_graph(g,bad) is None
    g=reflect(64);p=compile_finite_domain_graph(g)
    assert p and p.bits==64 and p.hull_size==1<<64 and p.proof()["hull_states"] is None
    assert p.translation_rank==64 and p.proof()["reachable_states"]==1<<64
    # No full orbit enumeration needed: every original labelled row was
    # verified on its local alphabet; exercise independently sampled states.
    for k in (0,(1<<64)-1,0x123456789abcdef0):
        x=[1 if not k>>i&1 else 2147483646 for i in range(64)]
        for label in (0,31,63):assert p.decode(p.graph.successor(p.encode(x),label))==g.successor(x,label)
    pending=[]
    baseline,proof=compile_traversal_coordinates(g,preset="maxmemory",env={},deferred_projection=pending)
    assert pending and isinstance(pending[0][1],_FiniteDomainProof)

def test_coupled_sum_uses_smaller_field_without_asserting_product_reachability():
    n=8;a=[]
    for toggle in (0,1):
        m=[int(i==j) for i in range(n) for j in range(n)]
        m[toggle*n+toggle]=-1;m[toggle*n+3]=1;m[2*n:3*n]=[1,1]+[0]*(n-2)
        a.append((m,65537))
    g=GraphDefinition.matrix(n,1,a,[0,0,0,1,0,0,0,0])
    p=compile_finite_domain_graph(g)
    assert p and p.prime==2 and p.mode=="binary-polynomial" and p.bits==5 and p.hull_size==12
    # The earlier exact ternary index chart is retained as a valid
    # independent representation, but the joint binary span is narrower.
    from multigpubfs.finite_domain_coordinates import _compile
    ternary=_compile(g,supplied={"mode":"index","domains":p.proof()["domains"]})
    assert ternary and ternary.prime==3 and ternary.bits==6
    assert sum(g.exact_layer_sizes(12))==7
    oracle(g,p,12);oracle(g,ternary,12)

def test_closed_binary_function_span_enlarges_index_features_only_when_needed():
    # A six-cycle is not affine on root-first numeric indices over F7.
    # The finite-space binary pullbacks are still closed after adding
    # independent feature functions, with no full state-vector program.
    n=16;m=[int(i==j) for i in range(n) for j in range(n)];m[0]=3
    g=GraphDefinition.matrix(n,1,[(m,7)],[1]+[0]*(n-1))
    p=compile_finite_domain_graph(g)
    assert p and p.mode=="binary-function" and p.prime==2 and p.hull_size==6
    assert len(p.features[0])>3
    oracle(g,p,6)
    assert restore_finite_domain_graph(g,p.proof()).proof()==p.proof()


def test_signed_mixed_modulus_chart_and_archive_replay(tmp_path,monkeypatch):
    import json,pytest
    from types import SimpleNamespace
    from test_root_module_coordinates import _write_native
    from multigpubfs.traversal_coordinates import restore_traversal_result
    from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states,_column_graph
    n=8
    g=GraphDefinition.matrix(n,2,[([0]*(n*n),0),([0]*(n*n),3)],[-1]+[0]*(2*n-1))
    p=compile_finite_domain_graph(g)
    assert p and p.hull_size==2 and p.bits==1
    oracle(g,p,2)
    native=p.graph;proof=_FiniteDomainProof(p)
    layers=native.exact_layers(2);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(tmp_path,native,
        SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous);report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    result=restore_traversal_result(g,native,tmp_path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(result["state_archive"]))
    monkeypatch.setattr("multigpubfs.finite_domain_coordinates.compile_finite_domain_graph",
        lambda *_a,**_kw:pytest.fail("archive replay ran proposal search"))
    for depth,rows in enumerate(g.exact_layers(2)):
        assert sorted(iter_archived_states(tmp_path,archive,depth))==sorted(map(tuple,rows))
    archive["coordinates"]["domains"][0][1]=1
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        _column_graph(g,archive)
