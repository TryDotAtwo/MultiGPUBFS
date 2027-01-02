from multigpubfs import GraphDefinition
from multigpubfs.matrix_residue import compile_matrix_residue
from multigpubfs.affine_packed import certificate,PACKED_ROOTED_BOX_ABI
from multigpubfs.finite_domain_coordinates import compile_finite_domain_portfolio,restore_finite_domain_graph
from multigpubfs.traversal_coordinates import compile_traversal_coordinates


def ternary_blocks(k,extra=0):
    n=3*k+1+extra;h=1<<62;anchor=n-1;ops=[]
    for j in range(k):
        for i in (3*j,3*j+1):
            for v in (0,h,-h):
                a=[int(r==c) for r in range(n) for c in range(n)]
                a[i*n:(i+1)*n]=[0]*n;a[i*n+anchor]=v
                ops.append((a,0))
    a=[0]*(n*n);a[-1]=1
    for j in range(k):a[(3*j+2)*n+3*j]=a[(3*j+2)*n+3*j+1]=1
    ops.append((a,3))
    return GraphDefinition.matrix(n,1,ops,[0]*(n-1)+[1])


def test_wide_rooted_prime_and_word_divisor_box_exact_transitions():
    for q in (2,3,4,5):
        n=71;matrix=[0]*(n*n);matrix[-1]=1
        for i in range(n-1):
            matrix[i*n+i]=(1<<63)-1 if q&(q-1)==0 else -1
            matrix[i*n+n-1]=1
        g=GraphDefinition.matrix(n,1,[(matrix,q)],[0]*(n-1)+[1])
        assert compile_matrix_residue(g,packed=True) is None
        p=compile_matrix_residue(g,packed=True,packed_extended=True)
        assert p and len(p.basis)==n-1 and p.modulus==q and not p.full_orbit
        cert=certificate(g,p)
        assert cert["adapter"]=="matrix-residue" and cert["rank_digits"]==70
        for k in range(q):
            d=tuple((i+k)%q for i in range(n-1));x=p.decode_digits(d)
            assert p.encode_digits(x)==d
            assert p.decode_digits(p.step_digits(d,0))==tuple(g.successor(list(x),0))
    # An odd modulus cannot discard the signed-overflow proof.
    g=GraphDefinition.matrix(2,1,[([(1<<63)-1,1,0,1],3)],[0,1])
    assert compile_matrix_residue(g,packed=True,packed_extended=True) is None


def test_exact_portfolio_preserves_alternatives_and_archive_receipts():
    g=ternary_blocks(1,12);p=compile_finite_domain_portfolio(g)
    assert p and {x.mode for x in p.charts}=={"binary-polynomial","field-polynomial"}
    assert len({x.graph.digest() for x in p.charts})==2
    layers=g.exact_layers(27)
    for c in p.charts:
        assert c.proof()["reachable_states"]==27
        assert restore_finite_domain_graph(g,c.proof()).proof()==c.proof()
        actual=c.graph.exact_layers(27)
        assert [sorted(c.decode(x) for x in layer) for layer in actual]==layers
    pending=[];bounds={}
    compile_traversal_coordinates(g,preset="maxmemory",env={},deferred_projection=pending,orbit_bounds=bounds)
    assert {x[1].plan.mode for x in pending}=={"binary-polynomial","field-polynomial"}
    assert bounds["certified_reachable_states"]==27
    assert all(x[1].acquisition_attempts for x in pending)
