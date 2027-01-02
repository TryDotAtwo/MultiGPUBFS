"""Paired ordinary public API comparison on a fixed illustrative control."""
from profile_dominance_matrix import build_graph,independent_quotient_histogram
from multigpubfs import open_session
from multigpubfs.profile_multiplicity_quotient import MultiplicityRace
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch
import sys

original=MultiplicityRace.__init__
def disable(self,*args,**kwargs):
    original(self,*args,**kwargs)
    self.enabled=False

for k in map(int,sys.argv[1:] or ("8","16","32")):
    g,_=build_graph(k);hist,_=independent_quotient_histogram(k)
    for enabled in (False,True):
        with TemporaryDirectory() as out:
            started=monotonic()
            if enabled:
                with open_session(gpus=1,output_root=out) as session:r=session.bfs(g)
            else:
                with patch.object(MultiplicityRace,"__init__",disable):
                    with open_session(gpus=1,output_root=out) as session:r=session.bfs(g)
            elapsed=monotonic()-started
            assert tuple(r.layer_sizes)==hist
            print(k,enabled,r.execution_backend,sum(r.layer_sizes),elapsed,
                   r.report.get("coupled_matrix_group_profile_quotient"),flush=True)
