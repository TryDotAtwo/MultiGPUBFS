from itertools import product

import pytest

from multigpubfs import GraphDefinition
from multigpubfs.rooted_crt_coordinates import compile_rooted_crt,primary_factors
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate


def disjoint_primary_graph(q,counts,columns=1):
    factors=primary_factors(q)
    n=sum(counts)+1
    root=[(i+3*j)%q for i in range(n-1) for j in range(columns)]+[1]*columns
    moves=[];at=0
    for p,k in zip(factors,counts,strict=True):
        for i in range(at,at+k):
            m=[int(x==y) for x in range(n) for y in range(n)]
            m[i*n+n-1]=q//p
            moves.append((m,q))
        at+=k
    # Preserve duplicate label multiplicity; include a singular map
    # that freezes all moving digits at the original root in each ring.
    if columns==1:
        m=[0]*(n*n)
        for i,v in enumerate(root):m[i*n+n-1]=v
        moves.append((m,q))
        moves.append(moves[0])
    return GraphDefinition.matrix(n,columns,moves,root)


def test_crt_disjoint_primary_exact_full_product_and_layers():
    for q,counts in ((6,(2,1)),(12,(1,2)),(18,(2,1)),(30,(1,2,1))):
        for c in (1,2):
            graph=disjoint_primary_graph(q,counts,c)
            base=compile_rooted_sparse_certificate(graph)
            chart=compile_rooted_crt(graph)
            assert chart.rank<base["rank_digits"]
            assert chart.valid([0]*chart.rank)
            assert chart.decode([0]*chart.rank)==tuple(graph.start)
            keys=[z for z in product(range(q),repeat=chart.rank) if chart.valid(z)]
            assert len(keys)==chart.box_size
            decoded={chart.decode(z) for z in keys}
            assert len(decoded)==chart.box_size
            layers=graph.exact_layers(chart.box_size+1)
            assert {tuple(x) for layer in layers for x in layer}==decoded
            for z in keys:
                for label in range(graph.generator_count):
                    assert chart.decode(chart.step(z,label))==tuple(graph.successor(list(chart.decode(z)),label))
            visited=set();front={tuple([0]*chart.rank)};sizes=[]
            while front:
                sizes.append(len(front));visited|=front
                front={chart.step(z,g) for z in front for g in range(graph.generator_count)}-visited
            assert sizes==list(map(len,layers))
            if len(set(chart.ranks))>1:
                with pytest.raises(ValueError):chart.decode([1]*chart.rank)


def test_crt_prime_power_fallback():
    for q in (2,3,4,8,9,25):
        graph=disjoint_primary_graph(q,(2,))
        assert compile_rooted_crt(graph) is None


def test_crt_crossing_primary_synchrony_partitions():
    # The two independently exact equality partitions cross. No single
    # equality chart over q can exploit this; decoding a physical row
    # may require two distinct packed digits with CRT coefficients.
    for q in (6,12,18,20):
        p,t=primary_factors(q);n=5
        mapping=((0,0,1,1),(0,1,0,1))
        root=[1,2,3,4,1];root=[x%q for x in root]
        ops=[]
        for mod,classes in zip((p,t),mapping):
            e=(q//mod)*pow(q//mod,-1,mod)%q
            for group in (0,1):
                m=[int(i==j) for i in range(n) for j in range(n)]
                for i,z in enumerate(classes):
                    if z==group:m[i*n+n-1]=e
                ops.append((m,q))
                # A labelled cross-class shear within only this primary
                # component. Root differing by coordinate is intentional.
                m=[int(i==j) for i in range(n) for j in range(n)]
                src=classes.index(1-group)
                for i,z in enumerate(classes):
                    if z==group:
                        m[i*n+src]=e;m[i*n+n-1]=(-e*root[src])%q
                ops.append((m,q))
        graph=GraphDefinition.matrix(n,1,ops,root)
        chart=compile_rooted_crt(graph)
        assert chart.rank==2 and chart.ranks==(2,2) and chart.box_size==q*q
        assert max(map(len,chart.decoder))==2
        physical={chart.decode(z) for z in product(range(q),repeat=2)}
        assert len(physical)==q*q
        for z in product(range(q),repeat=2):
            for g in range(len(ops)):
                assert chart.decode(chart.step(z,g))==tuple(graph.successor(list(chart.decode(z)),g))


def test_crt_ordinary_archive_and_restore_without_discovery(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates,restore_traversal_result
    from multigpubfs.traversal_receipt import (write_analytic_state_archive,write_state_archive,
        iter_archived_states,_column_graph)
    from multigpubfs.rooted_crt_coordinates import restore_rooted_crt_graph
    from tests.test_traversal_coordinates import _write_native
    graph=disjoint_primary_graph(6,(2,1))
    native,proof=compile_traversal_coordinates(graph,preset="maxmemory",env={},save_all_states=True)
    assert proof["kind"]=="matrix-rooted-crt-v1" and native.state_elements==3
    assert proof["hull_states"]==12 and proof["reachable_states"]==12
    plan=proof.plan
    for depth,layer in enumerate(graph.exact_layers(100)):
        for x in layer:
            z=plan.encode(x)
            assert plan.decode(z)==x
            for label in range(graph.generator_count):
                assert plan.decode(native.successor(z,label))==graph.successor(x,label)
    with pytest.raises(ValueError):plan.decode([0,1,1]) # inactive mod-3 residue
    with pytest.raises(ValueError):plan.decode([0,0,0]) # wrong affine anchor
    layers=native.exact_layers(100);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(tmp_path,native,
        SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    result=restore_traversal_result(graph,native,tmp_path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(result["state_archive"]))
    monkeypatch.setattr("multigpubfs.rooted_crt_coordinates.compile_rooted_crt_graph",
                        lambda *_a,**_kw:pytest.fail("archive repeated discovery"))
    assert restore_rooted_crt_graph(graph,archive["coordinates"]).proof()==proof
    # Old schema-1 archive without a lower-bound acquisition remains valid.
    from copy import deepcopy
    legacy=deepcopy(archive["coordinates"])
    for key in ("translation_bound","reachable_lower_bound","reachable_states"):legacy.pop(key,None)
    assert restore_rooted_crt_graph(graph,legacy).proof()==legacy
    forged=deepcopy(archive["coordinates"]);forged["translation_bound"]["lower_bound"]+=1
    assert restore_rooted_crt_graph(graph,forged) is None
    for depth,layer in enumerate(graph.exact_layers(100)):
        assert sorted(iter_archived_states(tmp_path,archive,depth))==sorted(map(tuple,layer))
    archive["coordinates"]["transitions"][0][0][1]=(archive["coordinates"]["transitions"][0][0][1]+1)%6
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):_column_graph(graph,archive)


def test_residue_and_rooted_support_exact_same_program():
    from multigpubfs.matrix_residue import compile_matrix_residue
    from multigpubfs.affine_packed import certificate
    from multigpubfs.rooted_sparse_packed import residue_support_wire
    from copy import deepcopy
    for q,counts in ((6,(2,1)),(12,(1,2)),(30,(1,2,1))):
        graph=disjoint_primary_graph(q,counts)
        p=compile_rooted_sparse_certificate(graph)
        other=certificate(graph,compile_matrix_residue(graph,packed=True,packed_extended=True))
        assert residue_support_wire(other)==bytes.fromhex(p["rooted_program"])
        bad=deepcopy(other);bad["move_deltas"][0][0]=(bad["move_deltas"][0][0]+1)%q
        assert residue_support_wire(bad)!=bytes.fromhex(p["rooted_program"])
        bad=deepcopy(other);bad["basis"][0][0]=0
        assert residue_support_wire(bad) is None


def test_crt_and_other_charts_combine_distinct_certified_bounds():
    from types import SimpleNamespace
    from multigpubfs.finite_domain_projection import compare_finite_domain_portfolio
    graph=disjoint_primary_graph(6,(2,1))
    a=SimpleNamespace(source_digest=graph.digest(),graph=graph,hull_size=18,lower_bound=2)
    b=SimpleNamespace(source_digest=graph.digest(),graph=graph,hull_size=12,lower_bound=6)
    result=compare_finite_domain_portfolio(graph,((graph,a),(graph,b)),[],{}, {},None,None,
                                          lambda *_:pytest.fail("unsupported native query"))
    assert result["bounded_box_states"]==12 and result["reachable_lower_bound"]==6
    b.reachable_upper_bound=8
    result=compare_finite_domain_portfolio(graph,((graph,a),(graph,b)),[],{}, {},None,None,None)
    assert result["bounded_box_states"]==8
    a.lower_bound=13
    with pytest.raises(ValueError,match="FINITE_DOMAIN_PORTFOLIO_BOUNDS"):
        compare_finite_domain_portfolio(graph,((graph,a),(graph,b)),[],{}, {},None,None,None)


def test_crt_graph_rejects_mixed_modulus_and_wrap():
    from multigpubfs.rooted_crt_coordinates import compile_rooted_crt_graph
    identity=[1,0,0,1]
    for graph in (GraphDefinition.matrix(2,1,[(identity,6),(identity,12)],[0,1]),
                  GraphDefinition.matrix(2,1,[([1<<62,0,0,1],6)],[0,1]),
                  GraphDefinition.matrix(2,1,[(identity,6)],[6,1])):
        assert compile_rooted_crt_graph(graph) is None
    assert compile_rooted_crt_graph(disjoint_primary_graph(6,(2,1)),deadline=0) is None


def test_crt_translation_subgroup_proves_proper_orbit():
    from multigpubfs.rooted_crt_coordinates import compile_rooted_crt_graph,restore_rooted_crt_graph
    q=6;n=4
    # Two mod-3 coordinates are correlated by a nonunit-free slope;
    # equality refinement cannot identify them. Mod-2 contributes one
    # independent coordinate, so the CRT box has 18 points but the orbit 6.
    a=[int(i==j) for i in range(n) for j in range(n)]
    b=a.copy();a[0*n+3]=2;a[1*n+3]=4;b[2*n+3]=3
    graph=GraphDefinition.matrix(n,1,[(a,q),(b,q)],[0,0,0,1])
    chart=compile_rooted_crt_graph(graph)
    assert chart and chart.hull_size==18 and chart.lower_bound==6
    assert chart.reachable_upper_bound==6 and chart.proof()["reachable_states"]==6
    assert chart.graph._data["expected_max_unique_states"]==6
    assert sum(map(len,graph.exact_layers(100)))==6
    assert restore_rooted_crt_graph(graph,chart.proof()).proof()==chart.proof()


def test_crt_normal_translation_archive_and_forged_count():
    from multigpubfs.rooted_crt_coordinates import compile_rooted_crt_graph,restore_rooted_crt_graph
    from copy import deepcopy
    q=30;n=4;ops=[]
    for i,p in enumerate(primary_factors(q)):
        # Equal-linear pairs, no assumption of pure translations. Only
        # the admitted ideal in this primary component is relevant.
        for b in (0,q//p):
            a=[int(j//n==j%n) for j in range(n*n)]
            a[i*n+i]=-1;a[i*n+n-1]=b
            ops.append((a,q))
    graph=GraphDefinition.matrix(n,1,ops,[0,0,0,1])
    plan=compile_rooted_crt_graph(graph)
    assert plan is not None
    assert plan.translation_bound.mode=="normal"
    assert plan.translation_bound.exact_orbit and plan.lower_bound==30
    proof=plan.proof()
    assert restore_rooted_crt_graph(graph,proof).proof()==proof
    forged=deepcopy(proof);forged["translation_bound"]["lower_bound"]+=1
    assert restore_rooted_crt_graph(graph,forged) is None
    assert plan.lower_bound==sum(map(len,graph.exact_layers(100)))
