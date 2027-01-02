"""Reuse exact proof objects only within the active traversal request."""
from time import monotonic
import pytest
from multigpubfs import GraphDefinition
from multigpubfs import affine_coordinates as affine
from multigpubfs.affine_semantic_cache import affine_semantic_scope,active_scope
from multigpubfs.memory_admission import _compile_affine_semantics

def _graph(names=None,hint=None,start=(0,1)):
    return GraphDefinition.permutation([[1,0]],list(start),generator_names=names,
                                       expected_max_unique_states=hint)

def test_positive_semantics_reused_by_separate_catalogs_only_inside_request(monkeypatch):
    original=affine.compile_permutation_coordinates;calls=[]
    def compile(*a,**kw):
        calls.append(1);return original(*a,**kw)
    monkeypatch.setattr(affine,"compile_permutation_coordinates",compile)
    g=_graph();a={};b={}
    with affine_semantic_scope() as scope:
        value=_compile_affine_semantics(g,"permutation",{}, {},None,a)
        assert value[0] is not None
        assert _compile_affine_semantics(GraphDefinition.from_dict(g.to_dict()),"permutation",{}, {},None,b) is value
        assert b["permutation"] is value and len(calls)==1
        _compile_affine_semantics(_graph(names=["other"]),"permutation",{}, {},None,{})
        _compile_affine_semantics(_graph(hint=2),"permutation",{}, {},None,{})
        _compile_affine_semantics(_graph(start=(1,0)),"permutation",{}, {},None,{})
        _compile_affine_semantics(g,"permutation",{"changed":True},{},None,{})
        assert len(calls)==5 and len(scope.values)==5
        scope.retain_graph(g)
        assert len(scope.values)==2
        _compile_affine_semantics(_graph(names=["other"]),"permutation",{}, {},None,{})
        assert len(scope.values)==2 and len(calls)==6
        with pytest.raises(affine.AffineBudgetExceeded,match="AFFINE_COMPILE_DEADLINE"):
            _compile_affine_semantics(g,"permutation",{}, {},monotonic()-1,{})
        scope.release_for(g)
        assert not scope.values and scope.consumed
        _compile_affine_semantics(g,"permutation",{}, {},None,{})
        assert len(calls)==7 and not scope.values
    assert active_scope() is None and not scope.values
    with affine_semantic_scope():
        _compile_affine_semantics(g,"permutation",{}, {},None,{})
    assert len(calls)==8

@pytest.mark.parametrize("fail",["missing","budget","error"])
def test_negative_evidence_never_survives_catalog(monkeypatch,fail):
    calls=[]
    def compile(*a,**kw):
        calls.append(1)
        if fail=="missing":return None
        if fail=="budget":raise affine.AffineBudgetExceeded("AFFINE_COMPILE_WORK_LIMIT")
        raise ValueError("TEST")
    monkeypatch.setattr(affine,"compile_permutation_coordinates",compile)
    with affine_semantic_scope() as scope:
        for _ in range(2):
            if fail=="missing":
                assert _compile_affine_semantics(_graph(),"permutation",{}, {},None,{})==(None,None)
            else:
                with pytest.raises(ValueError):_compile_affine_semantics(_graph(),"permutation",{}, {},None,{})
        assert len(calls)==2 and not scope.values

def test_structural_proof_revalidates_native_environment(monkeypatch):
    from multigpubfs import matrix_native_bridge as bridge
    from test_multi_separable_coordinates import _matrix_source
    g,_,_=_matrix_source(2,1)
    caps={"bitmap_dense_matrix_structural_v1":True,"bitmap_matrix_structure_flag_v2":True}
    calls=[];original=bridge.compile_matrix_structural_bridge
    def compile(*a,**kw):
        calls.append(1);return original(*a,**kw)
    monkeypatch.setattr(bridge,"compile_matrix_structural_bridge",compile)
    with affine_semantic_scope():
        value=_compile_affine_semantics(g,"matrix-structural",caps,{},None,{})
        assert value[1] is not None and value[1].canonical is not None
        with pytest.raises(ValueError,match="MATRIX_STRUCTURAL_EXPLICIT_OVERRIDE"):
            _compile_affine_semantics(g,"matrix-structural",caps,{"MGBFS_DENSE_AFFINE_COORDINATES":"matrix"},None,{})
        assert _compile_affine_semantics(g,"matrix-structural",caps,{},None,{}) is value
        assert len(calls)==1
