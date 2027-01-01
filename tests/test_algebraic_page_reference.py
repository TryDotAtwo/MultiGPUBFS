from random import Random
import pytest
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.algebraic_page_reference import traverse_algebraic_pages


def _exact(graph):
    return tuple(frozenset(map(tuple,layer)) for layer in graph.exact_layers(1000))


def test_algebraic_pages_capacity_without_edge_credits():
    n=30;a=[0]*(n*n)
    for i in range(1,n):a[i*n+i-1]=1
    graph=GraphDefinition.matrix(n,1,[(a,2)],[1]+[0]*(n-1))
    baseline=traverse_algebraic_pages(graph,page_extent=1,future=False)
    rejected=traverse_algebraic_pages(graph,page_extent=1,max_pages=3,future=False)
    actual=traverse_algebraic_pages(graph,page_extent=1,max_pages=3)
    assert actual.complete and actual.layers==baseline.layers==_exact(graph)
    assert not rejected.complete
    assert baseline.peak_reserved_rows==n+1
    assert actual.peak_reserved_rows<=3
    assert actual.retired_pages>0


def test_independent_archive_lease_can_block_reclaim():
    n=8;a=[0]*(n*n)
    for i in range(1,n):a[i*n+i-1]=1
    graph=GraphDefinition.matrix(n,1,[(a,2)],[1]+[0]*(n-1))
    # Two pages suffice when no old archive storage remains leased.
    ready=traverse_algebraic_pages(graph,page_extent=1,max_pages=2,archive_lag=0)
    delayed=traverse_algebraic_pages(graph,page_extent=1,max_pages=2,archive_lag=3)
    assert ready.complete and ready.layers==_exact(graph)
    assert not delayed.complete


def test_page_reference_random_exact_layers_without_debit():
    rng=Random(61)
    for n,m in ((2,1),(2,2),(3,1)):
        for _ in range(15):
            q=rng.randrange(2,5)
            moves=[([rng.randrange(-2,3) for i in range(n*n)],q) for j in range(3)]
            g=GraphDefinition.matrix(n,m,moves,[rng.randrange(-1,q+1) for i in range(n*m)])
            expected=_exact(g)
            for placement in ("layer","fill"):
                actual=traverse_algebraic_pages(g,page_extent=3,seal=placement,
                                               evaluate_every_layer=True)
                assert actual.complete and actual.layers==expected


def test_nonrepresentable_counter_not_required_for_algebraic_page_proof():
    from multigpubfs.incoming_credit import incoming_credit_cap
    n=8
    # Word-ring map projects to zero: ambient kernel exceeds u64.
    graph=GraphDefinition.matrix(n,1,[([0]*(n*n),0)],[1]*n)
    assert incoming_credit_cap(graph).upper is None
    actual=traverse_algebraic_pages(graph,page_extent=1,evaluate_every_layer=True)
    assert actual.complete and actual.layers==_exact(graph)
