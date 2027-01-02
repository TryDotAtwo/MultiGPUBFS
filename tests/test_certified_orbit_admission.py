"""Coordinator proof is a resource hint, never a graph or output mutation."""
import pytest
from multigpubfs import GraphDefinition
from multigpubfs.traversal_coordinates import (
    CERTIFIED_ORBIT_BOUND_ENV as KEY, certified_orbit_environment, compile_traversal_coordinates,
)
from multigpubfs.memory_admission import traversal_policy_environment
from test_multi_separable_coordinates import _matrix_source

@pytest.mark.parametrize("count,expected", [
    (2,True),(2**64-1,True),(2**64,False),(0,False),(-1,False),(True,False),("2",False),(None,False),
])
def test_bound_validation_and_stale_environment(count,expected):
    g=GraphDefinition.permutation([[1,0]],[0,1],name="public",generator_names=["switch"])
    before=g.to_dict()
    env={KEY:"stale:1","OTHER":"retained"}
    bound={"graph_digest":g.digest(),"certified_reachable_states":count}
    actual=certified_orbit_environment(g,env,bound)
    assert (KEY in actual)==expected
    if expected:
        assert actual[KEY]==f"{g.digest()}:{count}"
        assert traversal_policy_environment(actual)[KEY]==actual[KEY]
    assert actual["OTHER"]=="retained" and env[KEY]=="stale:1"
    assert KEY not in certified_orbit_environment(g,env,dict(bound,graph_digest="wrong"))
    assert KEY not in certified_orbit_environment(g,env,None)
    assert g.to_dict()==before

@pytest.mark.parametrize("hint,expected",[(None,True),(1,False),(2,False),(3,True)])
def test_never_raise_explicit_hint(hint,expected):
    g=GraphDefinition.permutation([[1,0]],[0,1],expected_max_unique_states=hint)
    assert (KEY in certified_orbit_environment(g,{},dict(graph_digest=g.digest(),certified_reachable_states=2)))==expected

def test_certified_count_binds_the_retained_native_graph_without_changing_source():
    source,_,_=_matrix_source(4,2); before=source.to_dict(); bound={}; pending=[]
    baseline,proof=compile_traversal_coordinates(source,preset="maxmemory",env={},orbit_bounds=bound,deferred_projection=pending)
    assert bound==dict(graph_digest=baseline.digest(),certified_reachable_states=12**4)
    assert certified_orbit_environment(baseline,{},bound)[KEY]==f"{baseline.digest()}:{12**4}"
    assert baseline.to_dict()["expected_max_unique_states"] > 12**4 and source.to_dict()==before
    candidate,proof=pending[0]
    assert candidate.to_dict()["expected_max_unique_states"]==12**4
    assert KEY not in certified_orbit_environment(candidate,{},bound)
    assert KEY not in certified_orbit_environment(candidate,{},dict(bound,graph_digest=candidate.digest()))
