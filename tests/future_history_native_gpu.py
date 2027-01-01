"""Real-device gate for experimental future history, not a CPU benchmark.

Build the same revision with MGBFS_EXPERIMENTAL_CREDIT_HISTORY=ON.
Run: MGBFS_EXECUTABLE=... LD_LIBRARY_PATH=... python tests/future_history_native_gpu.py --devices 0,1
The default tests worlds 1,2,3,5 as available, never renting hardware.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
from multigpubfs import GraphDefinition
from multigpubfs.launch import run_graph


class SegmentDescriptor(ctypes.Structure):
    _fields_=[("slots",ctypes.c_void_p),("states",ctypes.c_void_p),("positions",ctypes.c_void_p),
              ("slots_count",ctypes.c_uint64),("capacity",ctypes.c_uint64),
              ("banks",ctypes.c_uint32),("position_item_bytes",ctypes.c_uint32)]


def validate(report,path,expected,complete=True):
    depth=len(report["layer_sizes"])
    assert report["layer_sizes"]==list(map(len,expected[:depth])),report
    if complete:
        assert report["status"]=="COMPLETE" and depth==len(expected),report
    states=json.loads((path/"states.json").read_text())
    assert sorted(states["current"])==expected[depth-1],states
    if depth>1:
        assert sorted(states["previous_small"])==expected[depth-2],states


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--devices",default="0")
    p.add_argument("--worlds",default="1,2,3,5")
    p.add_argument("--case",choices=("mixed-shift","root-seeded"),default="mixed-shift")
    p.add_argument("--seconds",type=float,default=120)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    devices=list(map(int,a.devices.split(",")))
    worlds=[int(v) for v in a.worlds.split(",") if int(v)<=len(devices)]
    if not worlds:raise ValueError("No requested world fits the supplied devices")
    native=os.environ["MGBFS_EXECUTABLE"]
    try:
        capabilities=json.loads(subprocess.check_output([native,"key-info"],text=True,timeout=a.seconds))
    except (subprocess.SubprocessError,OSError,ValueError) as e:
        print("UNVERIFIED_NATIVE_CAPABILITY",str(e));return 77
    if not capabilities.get("segmented_future_history_v3"):
        print("UNVERIFIED_FUTURE_V3_ABI_UNAVAILABLE");return 77
    root=a.output or Path(tempfile.mkdtemp(prefix="future-native-v3-"))
    root.mkdir(parents=True,exist_ok=True)
    n=32
    if a.case=="root-seeded":
        # The inaccessible last coordinate supplies both the missing first
        # chain coordinate and itself across the two labels. Their ambient
        # images span the full ring module, while the actual root span is
        # transient. This case must use the seed-derived certificate.
        rows=n+1
        keep=[int(i==j+1 and i<n or i==j==n) for i in range(rows) for j in range(rows)]
        feed=[int(i==j+1 and i<n or i==0 and j==n) for i in range(rows) for j in range(rows)]
        g=GraphDefinition.matrix(rows,1,[(keep,7),(feed,7)],[1]+[0]*(rows-1))
    else:
        rows=n
        shift=[int(i==j+1) for i in range(n) for j in range(n)]
        g=GraphDefinition.matrix(n,1,[(shift,2),(shift,3)],[1]+[0]*(n-1))
    expected=g.exact_layers(n+2)
    # At most one retained branch class, n congruences and n terms
    # on this shift. A page descriptor, cursors and flags are distinct.
    # Allow that exact wire in a u32 owner spill workspace.
    one_page_scratch=16+rows*(16+16)+80+8+8+4+4
    queue=(one_page_scratch+3)//4
    base=dict(os.environ,MGBFS_SEGMENT_ROWS="1",MGBFS_SEGMENT_LAYER_STATS="1")
    base.pop("MGBFS_SEGMENT_TEST_BYTES",None)
    base.pop("MGBFS_SEGMENT_MAX_RANK_STATES",None)
    desc_bytes=ctypes.sizeof(SegmentDescriptor)
    evidence=[]
    def trial(label,world,strategy,env,capacity=None):
        path=root/label
        started=perf_counter()
        report=run_graph(g,path,devices=devices[:world],shards=1,owner_lanes=1,
            segment_rows=1,segment_strategy=strategy,memory_backend="segmented",
            autotune=False,queue_capacity=queue,_batch=max(1,queue//g.generator_count),
            max_seconds=a.seconds,executable=native,_native_env=env,capacity=capacity)
        return path,report,perf_counter()-started
    for world in worlds:
        for strategy in ("atomic","warp"):
            label=f"{a.case}-w{world}-{strategy}"
            path,baseline,total=trial(label+"-baseline",world,strategy,base)
            validate(baseline,path,expected)
            rank=baseline["segment_memory_by_rank"]
            if any("future_history" not in x for x in rank):
                print("UNVERIFIED_FUTURE_HISTORY_LIVE_ADMISSION",label)
                return 77
            assert all(x["rows_per_bank"]==1 and x["banks"]==1 for x in rank),rank
            assert all(x["future_history"]["retired_rows"]==0 for x in rank),rank
            extent=max(x["bytes_per_segment"] for x in rank)
            # Three physical extents plus simultaneous old/new two-
            # and three-entry descriptor arrays during the third allocation.
            budget=3*extent+(2+3)*desc_bytes
            pressured=dict(base,MGBFS_SEGMENT_TEST_BYTES=str(budget))
            path,report,wall=trial(label+"-pressure",world,strategy,pressured)
            validate(report,path,expected)
            mr=report["segment_memory_by_rank"]
            histories=[x["future_history"] for x in mr]
            assert sum(x["retired_rows"] for x in histories)>0,histories
            assert all(x["storage_allocated_bytes"]<=budget for x in mr),mr
            assert sum(x["all_time_distinct_rows"] for x in histories)==sum(map(len,expected)),histories
            assert any(x["cost"]["borrowed_peak_bytes"]>0 for x in histories),histories
            if a.case=="root-seeded" and not any(x["cost"].get("root_rebases",0)>0 for x in histories):
                print("UNVERIFIED_ROOT_SEEDED_LIVE_ADMISSION",label);return 77
            result=dict(case=label,budget_bytes_per_rank=budget,baseline_wall_seconds=total,
                pressure_wall_seconds=wall,rank_geometry=mr,exact_layers=True)
            evidence.append(result)
            print("PASS",json.dumps(result),flush=True)
            if world==1:
                path,capped,_=trial(label+"-logical-limit",world,strategy,pressured,capacity=10)
                validate(capped,path,expected,complete=False)
                assert capped["status"]=="INCOMPLETE" and len(capped["layer_sizes"])==10,capped
                assert capped["segment_memory_by_rank"][0]["future_history"]["all_time_distinct_rows"]==10,capped
            (root/"evidence.json").write_text(json.dumps(evidence,indent=2))
    print("FUTURE_V3_REAL_GPU_GATE_COMPLETE",root,flush=True)
    return 0


if __name__=="__main__":raise SystemExit(main())
