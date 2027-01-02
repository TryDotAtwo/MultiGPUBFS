"""Ordinary API warm replay on the same exact semantic request."""
from profile_dominance_matrix import build_graph,independent_quotient_histogram
from multigpubfs import open_session
from tempfile import TemporaryDirectory
from time import monotonic
import sys
for k in map(int,sys.argv[1:] or ("8","16","32")):
    graph,_=build_graph(k);hist,_=independent_quotient_histogram(k)
    with TemporaryDirectory() as out:
        with open_session(gpus=1,output_root=out) as session:
            for repeat in (0,1):
                started=monotonic();r=session.bfs(graph);elapsed=monotonic()-started
                assert tuple(r.layer_sizes)==hist
                print(k,repeat,elapsed,r.report.get("coupled_matrix_group_profile_quotient"),flush=True)
