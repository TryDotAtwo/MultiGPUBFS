from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import socket
import threading

import pytest

from multigpubfs.cluster_path_coordinates import collective_path_inputs
from multigpubfs.network_control import ControlStore
from test_permutation_binary_hull import truth_table_graph


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        return s.getsockname()[1]


@pytest.mark.parametrize("world,case",[(2,"accept"),(3,"peer_refusal"),(2,"payload_refusal"),
                                      (2,"outside"),(2,"expired"),(5,"accept")])
def test_collective_path_proof(world,case,monkeypatch):
    from multigpubfs import cluster_path_coordinates as module
    graph=truth_table_graph(6,symbols=(-1000,7000))
    targets=[graph.successor(graph.start,0),graph.successor(graph.start,6)]
    if case=="outside":
        bad=targets[0].copy();bad[0]=99;targets.append(bad)
    active=list(enumerate(targets))
    root_thread=threading.local()
    original=module.restore_permutation_binary_hull
    restored=[]
    def restore(*args,**kwargs):
        restored.append(root_thread.rank)
        if case=="peer_refusal" and root_thread.rank==1:return None
        return original(*args,**kwargs)
    monkeypatch.setattr(module,"restore_permutation_binary_hull",restore)
    port=_port()
    stores=[ControlStore("127.0.0.1",port,r,"binary-path",5) for r in range(world)]
    if case=="payload_refusal":monkeypatch.setattr(stores[0],"fits_json",lambda *_:False)
    end=perf_counter()-1 if case=="expired" else None
    def run(r):
        root_thread.rank=r
        return collective_path_inputs(stores[r],"job/3/path-coordinates/",r,world,graph,targets,active,
            preset="maxmemory",bidirectional=True,deadline=end)
    try:
        with ThreadPoolExecutor(max_workers=world) as ex:results=list(ex.map(run,range(world)))
        native,roots,proof,agreement=results[0]
        assert all((g.digest(),r,p,a)==(native.digest(),roots,proof,agreement) for g,r,p,a in results)
        if case=="accept":
            assert agreement["selected"]=="binary_hull"
            assert sorted(restored)==list(range(1,world))
            assert native.state_elements==7
            assert proof["kind"]=="permutation-rooted-binary-span-v1"
            assert agreement["rank_votes"]==[agreement["rank_votes"][0]]*world
            from multigpubfs.path_coordinates import restore_path_state
            assert [restore_path_state(row,proof) for row in roots]==targets
        else:
            assert agreement["selected"]=="baseline"
            assert proof is None or proof["kind"]!="permutation-rooted-binary-span-v1"
            if case=="peer_refusal":assert agreement["rank_votes"][1] is None
            if case=="payload_refusal":assert agreement["reason"]=="CONTROL_PAYLOAD_LIMIT"
            if case=="expired":assert agreement["reason"]=="TIME_LIMIT"
            if case=="outside":assert agreement["reason"]=="NO_ADMITTED_BINARY_PROOF"
    finally:
        for store in stores:store.close()


def test_cluster_native_nearest_preserves_physical_target_id(tmp_path,monkeypatch):
    from multigpubfs import cluster,launch
    pytest.importorskip("pyarrow")
    source=truth_table_graph(6,symbols=(-1000,7000))
    targets=[source.successor(source.successor(source.start,1),2),source.successor(source.start,0)]
    monkeypatch.setattr(cluster,"_path_native_runtime",lambda *_:("mgbfs",{}))
    monkeypatch.setattr(launch,"_require_memory_backend",lambda *_:{"graph_path_nearest_distributed_v1":True})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES",raising=False)
    runs=[]
    def native_call(graph,output,**kw):
        assert graph.action_kind=="matrix" and graph.state_elements==7
        assert tuple(graph.successor(graph.start,0))==kw["_path_targets"][1]
        runs.append((graph.digest(),kw["device"]))
        return dict(status="COMPLETE",stop_reason=None,d_min=1,target_index=1,generator_ids=[0],
                    search_confirmed_through_depth=1)
    monkeypatch.setattr(launch,"run_graph",native_call)
    port=_port();world=2
    stores=[ControlStore("127.0.0.1",port,r,"binary-path-run",5) for r in range(world)]
    nodes=[cluster.Cluster(cluster.Placement(r,r,world,"127.0.0.1",port,port+1,port+2,"binary-path-run"),stores[r],tmp_path)
           for r in range(world)]
    job=dict(options=dict(targets=targets,preset="maxmemory",direction="forward"))
    try:
        with ThreadPoolExecutor(max_workers=world) as ex:
            futures=[ex.submit(n._run_external_nearest,job,source,tmp_path/str(r)) for r,n in enumerate(nodes)]
            result,peer=[f.result() for f in futures]
        assert peer is None and len(runs)==2 and len({v[0] for v in runs})==1
        assert result.report["native_path_coordinate_agreement"]["selected"]=="binary_hull"
        assert result.report["native_path_coordinates"]["original_graph_sha256"]==source.digest()
        assert result.report["targets"]==targets
        assert list(result.iter_paths())==[dict(target_index=1,length=1,generator_ids=[0])]
    finally:
        for store in stores:store.close()
