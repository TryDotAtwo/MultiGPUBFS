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
    # A six-cycle is not affine on root-first numeric indices over F7,
    # but is affine on the actual cyclic quotient Z/6. The former
    # binary-function representation remains an exact fallback.
    n=16;m=[int(i==j) for i in range(n) for j in range(n)];m[0]=3
    g=GraphDefinition.matrix(n,1,[(m,7)],[1]+[0]*(n-1))
    p=compile_finite_domain_graph(g)
    assert p and p.mode=="cyclic-index" and p.prime==6 and p.hull_size==6 and p.bits==3
    from multigpubfs.finite_domain_coordinates import _compile
    old=_compile(g,supplied={"mode":"binary-function","domains":p.proof()["domains"]})
    assert old and old.prime==2 and len(old.features[0])>3
    oracle(g,p,6);oracle(g,old,6)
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


def cyclic_scalar_product(orders,modulus=31,*,fixed=0):
    # The actual physical alphabet is a multiplicative orbit, not the
    # additive index. Discover its finite cyclic coordinate automatically.
    from math import gcd
    n=len(orders)+fixed;moves=[]
    for i,order in enumerate(orders):
        a=next(a for a in range(1,modulus) if gcd(a,modulus)==1
               and pow(a,order,modulus)==1
               and all(pow(a,k,modulus)!=1 for k in range(1,order)))
        matrix=[int(j==k) for j in range(n) for k in range(n)]
        matrix[i*n+i]=a;moves.append((matrix,modulus))
    return GraphDefinition.matrix(n,1,moves,[1]*n)


def test_heterogeneous_cyclic_ideal_chart_and_restore():
    from math import prod,lcm
    from multigpubfs.finite_domain_coordinates import compile_finite_domain_portfolio
    g=cyclic_scalar_product((3,5,6),fixed=5)
    p=compile_finite_domain_graph(g)
    assert p.mode=="cyclic-index" and p.prime==30 and p.bits==8
    assert p.lower_bound==p.hull_size==90
    assert p.proof()["cyclic_orders"]==[3,5,6]+[1]*5
    assert p.proof()["cyclic_translation_lower"]==90
    oracle(g,p,90)
    assert restore_finite_domain_graph(g,p.proof()).proof()==p.proof()
    bad=deepcopy(p.proof());bad["cyclic_orders"][0]=2
    assert restore_finite_domain_graph(g,bad) is None
    bad=deepcopy(p.proof());bad["cyclic_translation_lower"]=89
    assert restore_finite_domain_graph(g,bad) is None
    assert any(c.mode=="cyclic-index" for c in compile_finite_domain_portfolio(g).charts)
    import pytest
    with pytest.raises(ValueError,match="FINITE_DOMAIN_NATIVE_IDEAL"):p.decode([1,0,0,1])


def test_cyclic_index_homomorphisms_mixed_orders_and_nonhomomorphic_refusal():
    from multigpubfs.finite_domain_coordinates import _cyclic_index_program,_Lease
    from multigpubfs.structural_storage import ProofStorage
    from itertools import product
    for orders in ((3,6),(6,4),(2,8),(3,5)):
        mi,mj=orders
        for a in range(mi):
            domains=tuple(tuple(range(n)) for n in orders)
            sources=(0,1);row=(0,0,sources,(1,a),0)
            table={p:(1+p[0]+a*p[1])%mi for p in product(*(range(n) for n in orders))}
            out=_cyclic_index_program(domains,[row],[table],_Lease(10000,10000,ProofStorage(None)))
            if (a*mj)%mi:assert out is None;continue
            q,features,values,mode=out
            b,terms=values[0][0,0]
            for point,v in table.items():
                actual=(b+sum(c*(q//orders[j])*point[j] for j,_,c in terms))%q
                assert actual==(q//mi)*v


def test_actual_full_cycle_reindexes_scrambled_root_discovery():
    # The first label generates a proper subcycle; exploration order is
    # not the actual cyclic basis. The full-cycle slice supplies one.
    n=12;I=[int(i==j) for i in range(n) for j in range(n)]
    a=I.copy();a[0]=2;b=I.copy();b[0]=3
    g=GraphDefinition.matrix(n,1,[(a,7),(b,7)],[1]+[0]*(n-1))
    p=compile_finite_domain_graph(g)
    assert p and p.mode=="cyclic-index" and p.bits==3 and p.lower_bound==6
    assert p.domains[0]==tuple(pow(3,k,7) for k in range(6))
    oracle(g,p,6)
    assert restore_finite_domain_graph(g,p.proof()).proof()==p.proof()


def test_composed_prime_primary_generators_discover_cyclic_index():
    # Neither actual generator cycles over all six values. Their
    # prime-primary components produce a full orbit without group search.
    n=12;I=[int(i==j) for i in range(n) for j in range(n)]
    a=I.copy();a[0]=2;b=I.copy();b[0]=6
    g=GraphDefinition.matrix(n,1,[(a,7),(b,7)],[1]+[0]*(n-1))
    p=compile_finite_domain_graph(g)
    assert p and p.mode=="cyclic-index" and p.bits==3 and p.lower_bound==6
    oracle(g,p,6)
    assert restore_finite_domain_graph(g,p.proof()).proof()==p.proof()

def test_composed_cycle_abelian_noncyclic_does_not_invent_group():
    from multigpubfs.finite_domain_coordinates import _composed_cycle,_Lease
    from multigpubfs.structural_storage import ProofStorage
    # Klein group of order four has exponent two, so no order-four
    # prime-primary component and no fabricated cyclic coordinate.
    moves=((1,0,3,2),(2,3,0,1))
    assert _composed_cycle(iter(moves),4,_Lease(1000,1000,ProofStorage(None))) is None


def test_cyclic_ideal_coordinate_archive_physical_roundtrip(tmp_path):
    from types import SimpleNamespace
    from test_root_module_coordinates import _write_native
    from multigpubfs.traversal_coordinates import restore_traversal_result
    from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states
    g=cyclic_scalar_product((3,5,6),fixed=5)
    p=compile_finite_domain_graph(g)
    native=p.graph;proof=_FiniteDomainProof(p)
    layers=native.exact_layers(p.hull_size);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(tmp_path,native,
        SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous);report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    result=restore_traversal_result(g,native,tmp_path,report,proof,save_all_states=True)
    archive=result["state_archive"]
    for depth,rows in enumerate(g.exact_layers(p.hull_size)):
        assert sorted(iter_archived_states(tmp_path,archive,depth))==sorted(map(tuple,rows))


def noncyclic_scalar_product(count,*,fixed=0,p=1009,q=1013):
    # CRT of subgroups of orders six and four in distinct prime fields:
    # no element cycles through all 24 actual physical values.
    def element(prime,order):
        return next(a for a in range(1,prime) if pow(a,order,prime)==1
                    and all(pow(a,k,prime)!=1 for k in range(1,order)))
    def crt(a,b):return a+p*((b-a)*pow(p,-1,q)%q)
    multipliers=(crt(element(p,6),1),crt(1,element(q,4)))
    n=count+fixed;moves=[]
    for i in range(count):
        for a in multipliers:
            matrix=[int(j==k) for j in range(n) for k in range(n)]
            matrix[i*n+i]=a;moves.append((matrix,p*q))
    return GraphDefinition.matrix(n,1,moves,[1]*n)


def test_noncyclic_abelian_local_domain_native_coordinates():
    g=noncyclic_scalar_product(1,fixed=15)
    p=compile_finite_domain_graph(g)
    assert p and p.mode=="abelian-index" and p.bits==5
    assert p.hull_size==24==p.lower_bound
    assert p.prime==12 and sorted(p.abelian_orders[0])==[4,6]
    oracle(g,p,24)
    assert restore_finite_domain_graph(g,p.proof()).proof()==p.proof()
    bad=deepcopy(p.proof());bad["abelian_codes"][0][1]=bad["abelian_codes"][0][0]
    assert restore_finite_domain_graph(g,bad) is None
    bad=deepcopy(p.proof());bad["abelian_orders"][0][0]=True
    assert restore_finite_domain_graph(g,bad) is None


def test_regular_abelian_basis_scrambled_and_coupled_generators():
    from random import Random
    from itertools import product
    from math import prod
    from multigpubfs.finite_regular_abelian_basis import acquire_abelian_index
    from multigpubfs.finite_domain_coordinates import _Lease
    from multigpubfs.structural_storage import ProofStorage
    rng=Random(317)
    for sizes in [(2,2),(4,6),(3,3,5),(2,4,8),(6,10),(2,3,5)]:
        states=list(product(*(range(n) for n in sizes)))
        rng.shuffle(states);root=states.index((0,)*len(sizes));states[0],states[root]=states[root],states[0]
        idx={s:i for i,s in enumerate(states)}
        shifts=[tuple(int(i<=j) for i in range(len(sizes))) for j in range(len(sizes))]
        rng.shuffle(shifts)
        maps=[tuple(idx[tuple((x+a)%m for x,a,m in zip(s,v,sizes))] for s in states) for v in shifts]
        r=acquire_abelian_index(maps,len(states),_Lease(1000000,1000000,ProofStorage(None)))
        assert r
        orders,codes=r
        assert prod(orders)==len(states)
        for m in maps:
            for v,a in enumerate(codes):
                assert codes[m[v]]==tuple((x+y)%d for x,y,d in zip(a,codes[m[0]],orders))


def test_abelian_index_mixed_coupled_pullbacks_all_points():
    from itertools import product
    from random import Random
    from math import prod
    from multigpubfs.finite_regular_abelian_basis import abelian_index_program
    from multigpubfs.finite_domain_coordinates import _Lease
    from multigpubfs.structural_storage import ProofStorage
    rng=Random(817)
    for _ in range(12):
        orders=((4,6),(2,3))
        code=[]
        for ds in orders:
            rows=list(product(*(range(n) for n in ds)));root=rows.pop(0)
            rng.shuffle(rows);code.append(tuple([root]+rows))
        code=tuple(code);domains=tuple(tuple(range(prod(ds))) for ds in orders)
        rules=[(0,0,(0,1),(1,1),0)];inverse={v:i for i,v in enumerate(code[0])}
        # Arbitrary exact cyclic homomorphisms between digit groups.
        input_orders=orders[0]+orders[1];weights=[]
        for m in orders[0]:
            weights.append(tuple(rng.choice([a for a in range(m) if a*d%m==0]) for d in input_orders))
        bias=tuple(rng.randrange(m) for m in orders[0]);table={}
        for point in product(*domains):
            flat=code[0][point[0]]+code[1][point[1]]
            value=tuple((b+sum(a*x for a,x in zip(w,flat)))%m
                        for m,w,b in zip(orders[0],weights,bias))
            table[point]=inverse[value]
        result=abelian_index_program(domains,rules,[table],[[0],[]],
                  _Lease(100000,100000,ProofStorage(None)),supplied=(orders,code))
        assert result
        (q,features,out,mode),index=result
        for point,value in table.items():
            encoded=tuple(tuple(x*(q//d) for x,d in zip(code[j][point[j]],orders[j]))
                          for j in range(2))
            for k,m in enumerate(orders[0]):
                b,terms=out[0][0,k]
                assert (b+sum(c*encoded[s][d] for s,d,c in terms))%q==(q//m)*code[0][value][k]
        bad=table.copy();p=next(reversed(bad));bad[p]=(bad[p]+1)%len(domains[0])
        assert abelian_index_program(domains,rules,[bad],[[0],[]],
                  _Lease(100000,100000,ProofStorage(None)),supplied=(orders,code)) is None


def test_box_shares_identical_local_programs_without_dropping_labels():
    from multigpubfs.finite_domain_coordinates import _rules,_box,_geometry,_Lease
    from multigpubfs.structural_storage import ProofStorage
    from multigpubfs import GraphDefinition
    g=noncyclic_scalar_product(1,fixed=15)
    raw=g._data["action"]["generators"];n=g.state_elements
    g=GraphDefinition.matrix(n,1,[(v["matrix"],v["modulo"]) for v in raw+raw],g.start)
    st=ProofStorage(None);rules,dep,_=_rules(g,st);_,_,entries,work=_geometry(g)
    domains,tables=_box(g,rules,dep,_Lease(work,entries+g.state_elements,st))
    assert len(tables)==n*4
    assert all(tables[i] is tables[2*n+i] for i in range(2*n))
    p=compile_finite_domain_graph(g);assert p is not None
    oracle(g,p,24)


def test_abelian_native_coordinate_archive_roundtrip(tmp_path):
    from types import SimpleNamespace
    from test_root_module_coordinates import _write_native
    from multigpubfs.traversal_coordinates import restore_traversal_result
    from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states
    g=noncyclic_scalar_product(1,fixed=15);p=compile_finite_domain_graph(g)
    native=p.graph;proof=_FiniteDomainProof(p)
    layers=native.exact_layers(p.hull_size);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(tmp_path,native,
        SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous);report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    result=restore_traversal_result(g,native,tmp_path,report,proof,save_all_states=True)
    for depth,rows in enumerate(g.exact_layers(p.hull_size)):
        assert sorted(iter_archived_states(tmp_path,result["state_archive"],depth))==sorted(map(tuple,rows))
