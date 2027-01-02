"""Offline acceptance-receipt checks; no physical test is claimed here."""
import importlib.util
from pathlib import Path
import pytest


def test_independent_control_and_receipt_failures(monkeypatch):
    source = Path(__file__).parents[1]/"benchmarks/preset-capacity"
    monkeypatch.syspath_prepend(str(source))
    spec = importlib.util.spec_from_file_location("graded_native_smoke", source/"graded_native_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    controls = list(module.controls())
    assert len(controls) == 6
    for name, _, graph in controls:
        layers = graph.exact_layers(100_000)
        sizes = list(map(len, layers))
        report = dict(status="COMPLETE", layer_sizes=sizes)
        assert module.check_exact(report, sizes, layers[-1], layers[-2], layers)
        with pytest.raises(RuntimeError, match="INCORRECT_COMPLETION"):
            module.check_exact(dict(report, layer_sizes=sizes[:-1]), sizes, [], [], layers)
        with pytest.raises(RuntimeError, match="INCORRECT_LAYER_PREFIX"):
            module.check_exact(dict(report, layer_sizes=sizes[:-1]+[sizes[-1]+1]), sizes, [], [], layers)
        with pytest.raises(RuntimeError, match="INCOMPLETE_SMALL_LAYER_SAMPLE"):
            module.check_exact(report, sizes, [], layers[-2], layers)
        with pytest.raises(RuntimeError, match="INCORRECT_LAYER_SAMPLE"):
            module.check_exact(report, sizes, layers[-1]+layers[-1], layers[-2], layers)
        assert not module.check_exact(dict(status="INCOMPLETE", layer_sizes=sizes[:1]),
                                      sizes, layers[0], [], layers)
    with pytest.raises(RuntimeError, match="PHYSICAL_PEAK_NOT_OBSERVED"):
        module.physical_peak({})
    module.physical_peak(dict(samples=1))


def test_explicit_distributed_controls_same_graph_and_reciprocal_owner_lease(monkeypatch):
    from multigpubfs import gpu_memory
    from time import monotonic
    source=Path(__file__).parents[1]/"benchmarks/preset-capacity"
    monkeypatch.syspath_prepend(str(source))
    spec=importlib.util.spec_from_file_location("graded_native_smoke",source/"graded_native_smoke.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # These are synthetic capabilities/inventory and peer observations
    # for checking the plan transformation, NOT measured hardware.
    caps=dict(graded_permutation_pull_v1=True,graded_permutation_push_metadata_bytes=32,
              graded_permutation_compact_push_metadata_bytes=32,
              rolling_graded_permutation_pull_v1=True,rolling_graded_permutation_push_metadata_bytes=32,
              rolling_graded_affine_pull_v1=True,rolling_graded_affine_push_metadata_bytes=32,
              lifted_tuple_grade_pull_v1=True,lifted_tuple_grade_compact_push_metadata_bytes=32,
              lifted_tuple_grade_rolling_push_metadata_bytes=32,
              ternary_permutation_pull_v1=True,ternary_permutation_hybrid_v1=True,
              ternary_permutation_owned_hybrid_metadata_bytes=56,ternary_permutation_peer_modes_v1=True)
    devices=(3,5,7,9,11);inventory=[dict(free_bytes=1<<30)]*len(devices)
    def peers(*args):
        return {(a,b):1 for a in devices for b in devices if a!=b}
    monkeypatch.setattr(gpu_memory,"discover_arena_peers",peers)
    monkeypatch.setattr(module._topspin,"_frontier_dependency",lambda *a:({},"test"))
    monkeypatch.setattr(module._topspin,"_invoke",lambda *a,**k:dict(
        atomic_peer_access=[[True]*5 for _ in devices],direct_peer_access=[[True]*5 for _ in devices]))
    cases={}
    for name,planner,graph in module.controls(True):
        exact=graph.exact_layers(100_000);kwargs=dict(deadline=monotonic()+5,witnessed_capacity_stop=True)
        if name in ("parity","ternary","rolling_permutation"):kwargs["reachable"]=sum(map(len,exact))
        if name=="ternary":kwargs["native"]="test"
        request=planner(graph,None,caps,{},devices,inventory,**kwargs)
        assert request
        partition=module.repartition_diagnostic(request,"test",{},devices,inventory,caps,kwargs["deadline"])
        assert all(partition["graded_plan"]["allocation_bytes"])
        assert partition["rank_domain"]==request["rank_domain"] and partition["owner_word_ends"][-1]==request["owner_word_ends"][-1]
        assert all(a<=r["free_bytes"] for a,r in zip(partition["graded_plan"]["guarded_bytes"],inventory))
        cases[name]=request
        if name=="ternary":assert all(partition["ternary_sparse_entries_by_rank"])
        else:assert all(partition["graded_push_core"])
    monkeypatch.setattr(gpu_memory,"discover_arena_peers",lambda *a:{(i,j):0 for i in devices for j in devices if i!=j})
    with pytest.raises(RuntimeError,match="ALL_OWNER_TOPOLOGY_OR_CAPACITY_REFUSAL"):
        module.repartition_diagnostic(cases["parity"],"test",{},devices,inventory,caps,monotonic()+5)
    monkeypatch.setattr(module._topspin,"_invoke",lambda *a,**k:dict(
        atomic_peer_access=[[i==j for j in range(5)] for i in range(5)],
        direct_peer_access=[[True]*5 for _ in range(5)]))
    serial=module.repartition_diagnostic(cases["ternary"],"test",{},devices,inventory,caps,monotonic()+5)
    assert serial["ternary_serial_peer"] and not any(k.startswith("ternary_sparse_") for k in serial)
