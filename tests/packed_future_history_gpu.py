"""Opt-in real-device gate for homogeneous packed future-image retirement."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from multigpubfs import GraphDefinition
from multigpubfs.affine_coordinates import compile_matrix_coordinates
from multigpubfs.affine_packed import certificate, execution_evidence
from multigpubfs.launch import run_graph
from future_history_native_gpu import validate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--devices",required=True)
    p.add_argument("--worlds",default="1,2,3,5")
    p.add_argument("--case",choices=("span","union"),default="span")
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seconds",type=float,default=180)
    args=p.parse_args()
    native=os.environ["MGBFS_EXECUTABLE"]
    cap=json.loads(subprocess.check_output([native,"key-info"],text=True))
    capability="segmented_packed_affine_future_union_v1" if args.case=="union" else "segmented_packed_affine_future_image_v1"
    if not cap.get(capability):
        print("UNVERIFIED_PACKED_FUTURE_ABI");return 77
    devices=list(map(int,args.devices.split(",")))
    root=args.output;root.mkdir(parents=True,exist_ok=True)
    if args.case=="span":
        tag,payload=20,8
        n=tag+payload+1
        operators=[]
        for bit in (0,1):
            a=[0]*(n*n)
            for i in range(1,tag):a[i*n+i-1]=1
            for i in range(tag+1,tag+payload):a[i*n+i-1]=1
            a[tag*n+n-1]=bit;a[n*n-1]=1
            operators.append((a,2))
        initial=[1]+[0]*(n-2)+[1]
        total=(1<<payload)-1+(tag-payload+1)*(1<<payload)
    else:
        tag,payload=8,5;n=2*tag+payload+1
        initial=[0]*n;initial[0]=initial[tag]=initial[-1]=1
        operators=[]
        for block in (0,1):
            for bit in (0,1):
                a=[0]*(n*n)
                for j in (0,1):
                    for i in range(tag):
                        if j!=block:a[(j*tag+i)*n+j*tag+i]=1
                        elif i:a[(j*tag+i)*n+j*tag+i-1]=1
                for i in range(payload):a[(2*tag+i)*n+2*tag+(i+payload-1)%payload]=1
                a[2*tag*n+n-1]=bit;a[-1]=1
                operators.append((a,2))
        total=sum(1<<min(payload,a+b) for a in range(tag+1) for b in range(tag+1))
    g=GraphDefinition.matrix(n,1,operators,initial)
    proof=certificate(g,compile_matrix_coordinates(g,precompress=False))
    expected=g.exact_layers(total)
    width=31
    base=dict(os.environ,MGBFS_SEGMENT_ROWS=str(width),MGBFS_SEGMENT_LAYER_STATS="1",
              MGBFS_SEGMENT_HASH_SERIES="0",MGBFS_SEGMENT_AFFINE_PACKED="matrix",
              MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED=proof["program_digest"])
    for k in ("MGBFS_SEGMENT_TEST_BYTES","MGBFS_SEGMENT_FULL_HISTORY","MGBFS_SEGMENT_MAX_RANK_STATES"):
        base.pop(k,None)
    class DirectoryDescriptor(ctypes.Structure):
        _fields_=[("states",ctypes.c_void_p),("keys",ctypes.c_void_p),("rows",ctypes.c_void_p),
                  ("capacity",ctypes.c_uint64),("banks",ctypes.c_uint32)]
    def trial(name,world,env):
        start=perf_counter();path=root/name
        report=run_graph(g,path,devices=devices[:world],shards=1,owner_lanes=1,
            segment_rows=width,segment_strategy="batch",memory_backend="segmented24",
            autotune=False,queue_capacity=256,_batch=32,max_seconds=args.seconds,
            executable=native,_native_env=env,**({"transport":"compact"} if world>1 else {}))
        return path,report,perf_counter()-start
    evidence=[]
    for world in map(int,args.worlds.split(",")):
        if world>len(devices):continue
        path,control,wall=trial(f"w{world}-baseline",world,base)
        validate(control,path,expected)
        ranks=control["segment_memory_by_rank"]
        if any("future_history" not in r for r in ranks):
            print("UNVERIFIED_PACKED_FUTURE_LIVE_ADMISSION",world);return 77
        peak_pages=0
        for i,r in enumerate(ranks):
            counts={}
            for line in (path/f"rank-{i}.log").read_text().splitlines():
                if "SEGMENT_LAYER_STATS " in line:
                    row=json.loads(line.split("SEGMENT_LAYER_STATS ",1)[1])
                    counts[row["depth"]]=row["accepted"]
            total=r["future_history"]["all_time_distinct_rows"]
            counts[0]=total-sum(counts.values())
            if not 0<=counts[0]<=1:
                print("UNVERIFIED_RANK_LAYER_COUNTS",world);return 77
            live=max(sum(counts.get(k,0) for k in range(max(0,d-1),d+2)) for d in range(len(expected)))
            if args.case=="union":
                # A zero in either saturated tag block can occur at
                # arbitrarily late word lengths. Its detector rows cannot
                # be assumed retireable. Charge the smaller of the exact
                # global count and this owner's entire later-layer count.
                recurrent=(2*tag+1)*(1<<payload)
                live+=min(recurrent,sum(counts.get(k,0) for k in range(tag,len(expected))))
            # At most two partially occupied boundaries per owner besides
            # the three consecutive layers, ceil to whole extents.
            peak_pages=max(peak_pages,(live+3*width-3)//width)
        extent=max(r["bytes_per_segment"] for r in ranks)
        directory=2*max(r.get("batch_hash_directory_bytes",0) for r in ranks)
        budget=peak_pages*extent+(2*peak_pages+1)*ctypes.sizeof(DirectoryDescriptor)+directory
        if budget>=max(r["storage_allocated_bytes"] for r in ranks):
            print("UNVERIFIED_PRESSURE_GEOMETRY",world,budget);return 77
        path,report,elapsed=trial(f"w{world}-pressure",world,dict(base,MGBFS_SEGMENT_TEST_BYTES=str(budget)))
        validate(report,path,expected)
        assert execution_evidence(report,proof)
        after=report["segment_memory_by_rank"]
        assert sum(r["future_history"]["retired_rows"] for r in after)>0
        assert all(r["return_radius_history"]["retired_rows"]==0 for r in after)
        if args.case=="union":
            assert all(r["future_history"]["cost"]["model"]=="packed-homogeneous-image-union-v1"
                       for r in after if r["future_history"]["retired_rows"])
        assert sum(r["future_history"]["all_time_distinct_rows"] for r in after)==sum(map(len,expected))
        assert all(r["storage_allocated_bytes"]<=budget for r in after)
        result=dict(case=args.case,world=world,budget_bytes_per_rank=budget,baseline_seconds=wall,pressure_seconds=elapsed,
                    geometry=after,exact_layers=True)
        evidence.append(result)
        (root/"evidence.json").write_text(json.dumps(evidence,indent=2))
        print("PASS",json.dumps(result),flush=True)
    return 0

if __name__=="__main__":raise SystemExit(main())
