from copy import deepcopy
from itertools import product
from types import SimpleNamespace
import json,pytest
from multigpubfs import GraphDefinition
from multigpubfs.finite_domain_coordinates import compile_finite_domain_graph,restore_finite_domain_graph,_Lease
from multigpubfs.finite_domain_polynomial import indicator_bank,evaluate,multiply
from multigpubfs.structural_storage import ProofStorage
from multigpubfs.traversal_coordinates import _FiniteDomainProof,restore_traversal_result
from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states,_column_graph


def or_blocks(b,extra=0):
    # Word labels assign/toggle high values. The odd-modulus label
    # observes a signed wrap and resets all its input coordinates.
    # H+H wraps to -2^63, whose residue mod3 equals H mod3 (1).
    n=3*b+1+extra;hi=1<<62;anchor=n-1;ops=[]
    for j in range(b):
        for index in (3*j,3*j+1):
            a=[int(i==k) for i in range(n) for k in range(n)]
            a[index*n+index]=-1;a[index*n+anchor]=hi
            ops.append((a,0))
    a=[0]*(n*n);a[-1]=1
    for j in range(b):
        a[(3*j+2)*n+3*j]=1;a[(3*j+2)*n+3*j+1]=1
    ops.append((a,3))
    return GraphDefinition.matrix(n,1,ops,[0]*(n-1)+[1])


def test_categorical_transform_and_multiplication_general_finite_domains():
    points=list(product(range(3),range(2),range(4)))
    table={p:(p[0]*p[2]+p[1]+p[2]**2+p[0])%5 for p in points}
    # Test exact transform over a nonbinary mixed alphabet, including
    # constant term and arbitrary nonlinear output.
    lease=_Lease(10000,10000,ProofStorage(lambda:None))
    bank=indicator_bank((0,0,(0,1,2),(1,1,1),5),table,lease)
    for p,out in table.items():
        for value in range(1,5):
            assert evaluate(bank.get(value,frozenset()),p)==int(value==out)
    a=frozenset(((),((0,1),),((1,1),),((0,2),(2,3))))
    b=frozenset((((0,1),),((0,2),),((0,1),(2,3))))
    z=multiply(a,b,lease)
    for p in points:assert evaluate(z,p)==evaluate(a,p)*evaluate(b,p)


def test_signed_wrap_induces_joint_boolean_feature_and_archive(tmp_path,monkeypatch):
    g=or_blocks(1,4);p=compile_finite_domain_graph(g)
    assert p and p.mode=="binary-polynomial" and p.bits==4 and p.hull_size==8
    assert any(len(term)>1 for poly in p.joint_features for term in poly)
    # Three injection features plus one necessary independent interaction.
    assert sum(map(len,p.features))==3
    layers=g.exact_layers(8);native=p.graph.exact_layers(8)
    for physical,coded in zip(layers,native,strict=True):
        assert sorted(p.decode(row) for row in coded)==physical
        for x in physical:
            z=p.encode(x);assert p.decode(z)==x
            for label in range(g.generator_count):
                assert p.decode(p.graph.successor(z,label))==g.successor(x,label)
            invalid=list(z);invalid[3]^=1
            with pytest.raises(ValueError,match="JOINT_FEATURE"):p.decode(invalid)
    assert restore_finite_domain_graph(g,p.proof()).proof()==p.proof()
    bad=deepcopy(p.proof());bad["joint_feature_basis"][3]=[]
    assert restore_finite_domain_graph(g,bad) is None
    from test_root_module_coordinates import _write_native
    sizes=list(map(len,native))
    rank,current,previous,limited=write_analytic_state_archive(tmp_path,p.graph,
        SimpleNamespace(iter_layer_states=lambda d:iter(native[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,p.graph,sizes,current,previous);report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    restored=restore_traversal_result(g,p.graph,tmp_path,report,_FiniteDomainProof(p),save_all_states=True)
    archive=json.loads(json.dumps(restored["state_archive"]))
    monkeypatch.setattr("multigpubfs.finite_domain_coordinates.compile_finite_domain_graph",
        lambda *_a,**_kw:pytest.fail("archive ran proposal"))
    for depth,layer in enumerate(layers):
        assert sorted(iter_archived_states(tmp_path,archive,depth))==sorted(map(tuple,layer))
    archive["coordinates"]["joint_feature_basis"][3]=[]
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):_column_graph(g,archive)


def test_many_coupled_blocks_no_global_enumeration_and_exact_samples():
    g=or_blocks(22);p=compile_finite_domain_graph(g)
    assert p and p.mode=="binary-polynomial" and p.bits==88 and p.hull_size==1<<66
    # Independent control and joint surjective assignments, not sampling,
    # certify the matching lower bound.
    assert p.proof()["reachable_states"]==1<<66
    assert len(p.proof()["control"]["unary"])==44
    assert len(p.proof()["control"]["promotions"])==1
    for pattern in (0,1,(1<<66)-1,0x123456789abcdef):
        x=[p.domains[i][(pattern>>i)&1] if len(p.domains[i])>1 else p.domains[i][0]
           for i in range(g.state_elements)]
        assert p.decode(p.encode(x))==x
        for label in (0,17,g.generator_count-1):
            assert p.decode(p.graph.successor(p.encode(x),label))==g.successor(x,label)
    assert compile_finite_domain_graph(g,deadline=0) is None


def test_general_prime_polynomial_span_verified_and_binary_selected_when_smaller():
    from multigpubfs.finite_domain_coordinates import _compile
    from multigpubfs.finite_domain_polynomial import _field_indicator_bank,_field_multiply,field_evaluate
    points=list(product(range(3),range(2),range(4)))
    table={p:(p[0]*p[2]+p[1]+p[2]**2+p[0])%5 for p in points}
    for prime in (3,5,7):
        lease=_Lease(10000,10000,ProofStorage(lambda:None))
        bank=_field_indicator_bank((0,0,(0,1,2),(1,1,1),5),table,prime,lease)
        for p,out in table.items():
            for value in range(1,5):
                assert field_evaluate(tuple(bank.get(value,{}).items()),p,prime)==int(value==out)
        a={():2,((0,1),):1,((0,2),(1,1)):2}
        b={((0,1),):2,((0,2),):1,((1,1),(2,3)):1}
        z=_field_multiply(a,b,prime,lease)
        for p in points:
            assert field_evaluate(tuple(z.items()),p,prime)==(
                field_evaluate(tuple(a.items()),p,prime)*field_evaluate(tuple(b.items()),p,prime))%prime
    # A ternary mixed-modulus example: arbitrary constant assignments and
    # a signed-wrap two-input sample. Compare BOTH verified feature spans.
    n=16;h=1<<62;ops=[]
    for i in (0,1):
        for v in (0,h,-h):
            a=[int(j==k) for j in range(n) for k in range(n)]
            a[i*n:(i+1)*n]=[0]*n;a[i*n+n-1]=v;ops.append((a,0))
    a=[0]*(n*n);a[-1]=1;a[2*n:3*n]=[1,1]+[0]*(n-2);ops.append((a,3))
    g=GraphDefinition.matrix(n,1,ops,[0]*(n-1)+[1])
    selected=compile_finite_domain_graph(g)
    assert selected and selected.mode=="binary-polynomial" and selected.bits==8
    field=_compile(g,supplied={"mode":"field-polynomial","domains":selected.proof()["domains"]})
    assert field and field.prime==3 and field.bits==12
    for p in (selected,field):
        assert p.hull_size==27 and restore_finite_domain_graph(g,p.proof()).proof()==p.proof()
        for physical,coded in zip(g.exact_layers(27),p.graph.exact_layers(27),strict=True):
            assert sorted(p.decode(row) for row in coded)==physical
            for x in physical:
                z=p.encode(x);assert p.decode(z)==x
                for label in range(g.generator_count):
                    assert p.decode(p.graph.successor(z,label))==g.successor(x,label)
