"""Request-local reuse of complete affine semantic proofs, not admissions."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
from hashlib import sha256

_scope=ContextVar("mgbfs_affine_semantic_scope",default=None)


def _graph_identity(graph):
    # Semantic graph digest deliberately ignores labels and user hints.
    # Neither may be silently substituted in a retained proof object.
    return sha256(graph.to_json().encode()).digest()


class _Scope:
    def __init__(self):
        self.values={}
        self.selected=None
        self.consumed=False

    def key(self,graph,adapter,capabilities):
        if self.consumed:
            return None
        identity=_graph_identity(graph)
        if self.selected is not None and self.selected!=identity:
            return None
        # All negotiated capability inputs are included. The actual
        # environment validity and live admission are rechecked on use.
        caps=json.dumps(capabilities,sort_keys=True,separators=(",",":"))
        return identity,adapter,caps

    def retain_graph(self,graph):
        self.selected=_graph_identity(graph)
        self.values={key:value for key,value in self.values.items() if key[0]==self.selected}

    def release_for(self,graph):
        # Catalog arms own their native receipts. Do not keep large
        # proof workspaces alive throughout the production traversal.
        if self.selected is not None and self.selected==_graph_identity(graph):
            self.values.clear()
            self.consumed=True


@contextmanager
def affine_semantic_scope():
    scope=_Scope()
    token=_scope.set(scope)
    try:
        yield scope
    finally:
        scope.values.clear()
        _scope.reset(token)


def active_scope():
    return _scope.get()
