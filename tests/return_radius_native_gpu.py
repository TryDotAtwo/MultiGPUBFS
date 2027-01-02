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
    p.add_argument("--action",choices=("permutation","matrix","restricted-matrix","packed-cyclic"),default="permutation")
    p.add_argument("--strategies")
    p.add_argument("--seconds",type=float,default=180)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    native=os.environ["MGBFS_EXECUTABLE"]
    capabilities=json.loads(subprocess.check_output([native,"key-info"],text=True))
    if not capabilities.get("segmented_return_radius_history_v1"):
        print("UNVERIFIED_RETURN_RADIUS_ABI");return 77
    packed=a.action=="packed-cyclic"
    strategies=a.strategies.split(",") if a.strategies else (["batch"] if packed else ["atomic","warp","batch"])
    if packed and (strategies!=["batch"] or not capabilities.get("segmented_packed_affine_return_radius_v1")):
        print("UNVERIFIED_PACKED_RETURN_ABI_OR_STRATEGY");return 77
    devices=list(map(int,a.devices.split(",")))
    worlds=[int(v) for v in a.worlds.split(",") if int(v)<=len(devices)]
    root=a.output or Path(tempfile.mkdtemp(prefix="return-radius-native-"))
    root.mkdir(parents=True,exist_ok=True)
    n=7
    start=list(range(3*n))
    moves=[]
    for j in range(0,3*n,3):
        g=start.copy();g[j:j+3]=[j+1,j+2,j];moves.append(g)
    if a.action in ("matrix","restricted-matrix"):
        # Directed order-three diagonal factors over Z/7Z; no inverse label.
        rows=n+int(a.action=="restricted-matrix")
        matrices=[]
        for i in range(n):
            matrices.append(([2 if r==c==i else int(r==c and r<n)
                              for r in range(rows) for c in range(rows)],7))
        graph=GraphDefinition.matrix(rows,1,matrices,[1]*n+[0]*(rows-n))
    else:
        graph=GraphDefinition.permutation(moves,start)
    expected=graph.exact_layers(3**n)
    width=7
    radius=2
    base=dict(os.environ,MGBFS_SEGMENT_ROWS=str(width),MGBFS_SEGMENT_LAYER_STATS="1")
    for key in ("MGBFS_SEGMENT_TEST_BYTES","MGBFS_SEGMENT_TEST_LIMIT","MGBFS_SEGMENT_FULL_HISTORY"):
        base.pop(key,None)
    packed_proof=None
    if packed:
        from multigpubfs.affine_coordinates import compile_cyclic_phase_coordinates
        from multigpubfs.affine_packed import certificate
        coords=compile_cyclic_phase_coordinates(graph)
        packed_proof=certificate(graph,coords)
        base.update(MGBFS_SEGMENT_AFFINE_PACKED="cyclic",
                    MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED=packed_proof["program_digest"])
    evidence=[]
    def trial(label,world,strategy,env):
        path=root/label
        started=perf_counter()
        transport={"transport":"compact"} if packed and world>1 else {}
        report=run_graph(graph,path,devices=devices[:world],shards=1,owner_lanes=1,
            segment_rows=width,segment_strategy=strategy,memory_backend="segmented24" if packed else "segmented",
            autotune=False,queue_capacity=256,_batch=32,max_seconds=a.seconds,
            executable=native,_native_env=env,**transport)
        return path,report,perf_counter()-started
    for world in worlds:
        for strategy in strategies:
            if strategy=="batch" and not capabilities.get("segmented_batch_return_radius_history_v1"):
                print("UNVERIFIED_BATCH_RETURN_ABI");return 77
            name=f"{a.action}-w{world}-{strategy}"
            # Raw-directory physical control independently of timing and
            # snapshot rebuild. Bounded snapshot subsets have a separate
            # exhaustive host oracle; no claim of their GPU acceptance.
            arm_base=dict(base,MGBFS_SEGMENT_HASH_SERIES="0") if strategy=="batch" else base
            path,original,seconds=trial(name+"-baseline",world,strategy,arm_base)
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
            if strategy=="batch":
                class BatchDescriptor(ctypes.Structure):
                    _fields_=[("states",ctypes.c_void_p),("keys",ctypes.c_void_p),("rows",ctypes.c_void_p),
                              ("capacity",ctypes.c_uint64),("banks",ctypes.c_uint32)]
                descriptor=ctypes.sizeof(BatchDescriptor)
                directory=max(r.get("batch_hash_directory_bytes",0) for r in rank)
                # Directory growth may briefly retain old/new arrays.
                directory*=2
            else:
                descriptor=ctypes.sizeof(SegmentDescriptor);directory=0
            budget=peak_pages*extent+(2*peak_pages+1)*descriptor+directory
            if budget>=max(r["storage_allocated_bytes"] for r in rank):
                print("UNVERIFIED_PRESSURE_GEOMETRY",name,budget);return 77
            path,report,wall=trial(name+"-pressure",world,strategy,dict(arm_base,MGBFS_SEGMENT_TEST_BYTES=str(budget)))
            validate(report,path,expected)
            after=report["segment_memory_by_rank"]
            histories=[r["return_radius_history"] for r in after]
            assert sum(r["retired_rows"] for r in histories)>0
            assert sum(r["all_time_distinct_rows"] for r in histories)==sum(map(len,expected))
            assert all(r["storage_allocated_bytes"]<=budget for r in after)
            # A rank that never encounters hard pressure need not buy matrix inversion.
            assert all(r["certificate"]["radius"] in (None,radius) for r in histories)
            assert all(r["certificate"]["radius"]==radius for r in histories if r["retired_rows"])
            if a.action=="matrix":
                assert all(r["certificate"]["model"]=="positive-return-matrix-ring-v1" for r in histories)
            elif a.action=="restricted-matrix":
                if not any(r["certificate"]["model"]=="positive-return-matrix-module-v1"
                           and r["retired_rows"] for r in histories):
                    print("UNVERIFIED_RESTRICTED_RETURN_LIVE_ADMISSION",name);return 77
            if packed:
                from multigpubfs.affine_packed import execution_evidence
                assert execution_evidence(report,packed_proof) is not None
                assert all(r["certificate"]["packed_program_digest"]==packed_proof["program_digest"] for r in histories)
                assert all(r["certificate"]["model"]=="positive-return-packed-translation-ring-v1"
                           for r in histories if r["retired_rows"])
            if strategy=="batch":
                assert sum(r["certificate"]["batch_removed_runs"] for r in histories)>0
                assert sum(r["certificate"]["batch_readback_bytes"] for r in histories)>0
            result=dict(case=name,budget_bytes_per_rank=budget,baseline_wall_seconds=seconds,
                        pressure_wall_seconds=wall,rank_geometry=after,exact_layers=True)
            evidence.append(result)
            print("PASS",json.dumps(result),flush=True)
            (root/"evidence.json").write_text(json.dumps(evidence,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
