"""Host-only native path graph-plan comparison, with synthetic inventory."""
import json,os
from test_permutation_binary_hull import truth_table_graph
from multigpubfs.path_coordinates import compile_native_path_coordinates,compile_path_coordinates
from multigpubfs.synchronized_coordinates import compile_synchronized
from multigpubfs.launch import run_graph,_compact_path_env
from multigpubfs import distributed_launch,cluster
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

exe=os.environ["MGBFS_EXECUTABLE"];env=dict(os.environ)
source=truth_table_graph(9,blocks=3,symbols=(-1000,7000))
targets=[source.successor(source.start,0),source.successor(source.start,source.generator_count-1)]
reduced,receipt=compile_synchronized(source,None)
projected=[tuple(t[i] for i in receipt["representative_positions"]) for t in targets]
baseline,base_roots,_=compile_path_coordinates(reduced,projected,deadline=None,byte_planes=True,bidirectional=False)
native,roots,proof=compile_native_path_coordinates(source,targets,deadline=None,byte_planes=True,bidirectional=False)
assert proof["kind"]=="permutation-rooted-binary-span-v1"
print("SOURCE",source.state_elements,"BASELINE",baseline.state_elements,"NEW",native.state_elements,flush=True)
for world in (2,3,5):
    inv=[dict(device=i,free_bytes=4<<30,total_bytes=4<<30,additional_reserve_bytes=2<<30,
              sm_count=80,compute_major=8,compute_minor=0,l2_bytes=4<<20,warp_size=32,
              threads_per_sm=2048,threads_per_block=1024,shared_bytes_per_sm=102400) for i in range(world)]
    for mode,flag in (("nearest","MGBFS_SEGMENT_NEAREST_V1"),("window","MGBFS_SEGMENT_WINDOW_V1")):
        path_env=dict(env,**{flag:"1","MGBFS_SEGMENT_PACKET_CONTROL_ADDR":"127.0.0.1:12345"})
        def plan(graph,goals):
            with TemporaryDirectory(prefix="binary-path-native-plan-") as temporary:
                directory=Path(temporary);definition=directory/"graph.json"
                definition.write_text(graph.to_json())
                def host_only(g,output,**kwargs):
                    # Use exactly the environment produced by the launch
                    # API, then the ordinary path compact transport ABI.
                    prepared=_compact_path_env(kwargs["native"],kwargs["native_env"],world,False,external=True)
                    assert prepared.get(flag)=="1"
                    assert prepared["MGBFS_GENERIC_PATH_WINDOW"]==("1" if mode=="window" else "0")
                    assert prepared["MGBFS_GENERIC_PATH_MAXMEMORY"]=="1"
                    return distributed_launch._execution_graph_plan(exe,prepared,definition,directory,inv,1,raise_refusal=True)
                with patch.dict(os.environ,{"WORLD_SIZE":str(world),"RANK":"0","LOCAL_RANK":"0"}),patch.object(cluster,"current_cluster",lambda:SimpleNamespace(placement=SimpleNamespace(world=world))),patch.object(distributed_launch,"run_external",host_only):
                    return run_graph(graph,directory/"out",executable=exe,backend="generic",autotune=False,
                        memory_backend="segmented24",segment_strategy="batch",memory_preset="maxmemory",
                        device=0,shards=1,_native_env=path_env,_path_targets=goals,
                        _path_window={"max_length":3,"disk_budget":1<<20} if mode=="window" else None)
        old=plan(baseline,base_roots);new=plan(native,roots)
        print(world,mode,"old",[(r["state_bytes"],r["capacity"]) for r in old.get("rank_plans",[])],
              "new",[(r["state_bytes"],r["capacity"]) for r in new.get("rank_plans",[])],flush=True)
