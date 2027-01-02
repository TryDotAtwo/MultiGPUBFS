"""Matched CPU acquisition stage: monolithic vs exact block module."""
from time import perf_counter
from math import prod
from test_rooted_flat_module import flat_row_correlation_graph
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate
from multigpubfs.rooted_crt_coordinates import _chart
from multigpubfs.rooted_ideal_key import least_ideal_key
from multigpubfs.rooted_flat_module import _block_chart,_components
from multigpubfs.structural_storage import ProofStorage

for count in (16,32,64):
    graph=flat_row_correlation_graph(12,count)
    began=perf_counter();source=compile_rooted_sparse_certificate(graph);startup=perf_counter()-began
    q,r,origin,mapping,labels=_chart(source)
    ds=least_ideal_key(q,r,labels).divisors
    results=[]
    for block in (False,True,True,False):
        began=perf_counter();storage=ProofStorage(lambda:None)
        if block:
            blocks,rows=_components(q,ds,labels,lambda:None)
            div=tuple(d for b,a in zip(blocks,rows) for d in _block_chart(q,b,ds,a,storage,lambda:None)[2])
        else:
            div=_block_chart(q,tuple(range(r)),ds,dict(enumerate(labels)),storage,lambda:None)[2]
        result=(block,perf_counter()-began,prod(q//d for d in div),len(div))
        assert result[2:]==(12**count,count)
        results.append(result)
    print(count,"source_seconds",startup,"ABBA",results,flush=True)
