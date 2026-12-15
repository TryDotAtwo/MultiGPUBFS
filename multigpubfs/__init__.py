"""Exact native GPU breadth-first search; CPU routines are verification oracles."""
from .graph_definition import GraphDefinition,from_cayleypy
from .launch import run_graph
from .catalog import from_catalog
from .generic_session import persistent_graph_workers
from .cayleypy_backend import NativeOptions, NativeBfsResult, bfs, enable_native, disable_native
from .api import BfsSession, TraversalResult, open_session
from .csr import CsrDataset, CsrShard, CsrTraversalResult
from .atlas import publish
from .preset_policy import compare_preset_runs

def __getattr__(name):
    # Keep the public function without importing the CLI before python -m runs it.
    if name == "prefetch_native":
        from .prefetch import prefetch_native
        return prefetch_native
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__=["GraphDefinition","from_cayleypy","from_catalog","run_graph",
         "NativeOptions","NativeBfsResult","bfs","enable_native","disable_native","prefetch_native","persistent_graph_workers",
         "BfsSession","TraversalResult","open_session","compare_preset_runs","publish","CsrDataset","CsrShard","CsrTraversalResult"]
