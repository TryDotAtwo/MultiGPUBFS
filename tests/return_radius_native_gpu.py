"""Real-device acceptance of positive-return-word private page retirement.

No GPU rental. Use MGBFS_EXECUTABLE and explicit available devices.
Pressure is derived from the observed rank-local layer counts, not guessed.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

from multigpubfs import GraphDefinition
from multigpubfs.launch import run_graph
from future_history_native_gpu import SegmentDescriptor, validate
import ctypes


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--devices",default="0")
    p.add_argument("--worlds",default="1,2,3,5")
    p.add_argument("--seconds",type=float,default=180)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    native=os.environ["MGBFS_EXECUTABLE"]
    capabilities=json.loads(subprocess.check_output([native,"key-info"],text=True))
    if not capabilities.get("segmented_return_radius_history_v1"):
        print("UNVERIFIED_RETURN_RADIUS_ABI");return 77
    devices=list(map(int,a.devices.split(",")))
    worlds=[int(v) for v in a.worlds.split(",") if int(v)<=len(devices)]
    root=a.output or Path(tempfile.mkdtemp(prefix="return-radius-native-"))
    root.mkdir(parents=True,exist_ok=True)
    n=7
    start=list(range(3*n))
    moves=[]
    for j in range(0,3*n,3):
        g=start.copy();g[j:j+3]=[j+1,j+2,j];moves.append(g)
    graph=GraphDefinition.permutation(moves,start)
    expected=graph.exact_layers(3**n)
    width=7
    radius=2
    base=dict(os.environ,MGBFS_SEGMENT_ROWS=str(width),MGBFS_SEGMENT_LAYER_STATS="1")
    for key in ("MGBFS_SEGMENT_TEST_BYTES","MGBFS_SEGMENT_TEST_LIMIT","MGBFS_SEGMENT_FULL_HISTORY"):
        base.pop(key,None)
    evidence=[]
    def trial(label,world,strategy,env):
        path=root/label
        started=perf_counter()
        report=run_graph(graph,path,devices=devices[:world],shards=1,owner_lanes=1,
            segment_rows=width,segment_strategy=strategy,memory_backend="segmented",
            autotune=False,queue_capacity=256,_batch=32,max_seconds=a.seconds,
            executable=native,_native_env=env)
        return path,report,perf_counter()-started
    for world in worlds:
        for strategy in ("atomic","warp"):
            name=f"w{world}-{strategy}"
            path,original,seconds=trial(name+"-baseline",world,strategy,base)
            validate(original,path,expected)
            rank=original["segment_memory_by_rank"]
            if any("return_radius_history" not in r for r in rank):
                print("UNVERIFIED_RETURN_RADIUS_LIVE_ADMISSION",name);return 77
            peak_pages=0
            for i,r in enumerate(rank):
                counts={}
                for line in (path/f"rank-{i}.log").read_text().splitlines():
                    if "SEGMENT_LAYER_STATS " in line:
                        row=json.loads(line.split("SEGMENT_LAYER_STATS ",1)[1])
                        counts[row["depth"]]=row["accepted"]
                total=r["return_radius_history"]["all_time_distinct_rows"]
                counts[0]=total-sum(counts.values())
                if sum(counts.values())!=total or not 0<=counts[0]<=1:
                    print("UNVERIFIED_RANK_LAYER_COUNTS",name);return 77
                live=max(sum(counts.get(k,0) for k in range(max(0,d-radius),d+2))
                         for d in range(len(expected)))
                # A sealed page crossing the oldest live layer may retain
                # up to width-1 older rows. Round to whole extents.
                peak_pages=max(peak_pages,(live+2*width-2)//width)
            extent=max(r["bytes_per_segment"] for r in rank)
            descriptor=ctypes.sizeof(SegmentDescriptor)
            budget=peak_pages*extent+(2*peak_pages+1)*descriptor
            if budget>=max(r["storage_allocated_bytes"] for r in rank):
                print("UNVERIFIED_PRESSURE_GEOMETRY",name,budget);return 77
            path,report,wall=trial(name+"-pressure",world,strategy,dict(base,MGBFS_SEGMENT_TEST_BYTES=str(budget)))
            validate(report,path,expected)
            after=report["segment_memory_by_rank"]
            histories=[r["return_radius_history"] for r in after]
            assert sum(r["retired_rows"] for r in histories)>0
            assert sum(r["all_time_distinct_rows"] for r in histories)==sum(map(len,expected))
            assert all(r["storage_allocated_bytes"]<=budget for r in after)
            assert all(r["certificate"]["radius"]==radius for r in histories)
            result=dict(case=name,budget_bytes_per_rank=budget,baseline_wall_seconds=seconds,
                        pressure_wall_seconds=wall,rank_geometry=after,exact_layers=True)
            evidence.append(result)
            print("PASS",json.dumps(result),flush=True)
            (root/"evidence.json").write_text(json.dumps(evidence,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
