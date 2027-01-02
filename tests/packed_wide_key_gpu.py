"""Opt-in physical test of exact separate-payload routing. No hardware rental."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from multigpubfs import GraphDefinition
from multigpubfs.affine_coordinates import compile_matrix_coordinates
from multigpubfs.affine_packed import certificate, execution_evidence, PACKED_WIDE_PAYLOAD_ABI
from multigpubfs.launch import run_graph
from future_history_native_gpu import validate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--devices",required=True)
    p.add_argument("--worlds",default="1,2,3,5")
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    native=os.environ["MGBFS_EXECUTABLE"]
    caps=json.loads(subprocess.check_output([native,"key-info"],text=True))
    if not caps.get(PACKED_WIDE_PAYLOAD_ABI):
        print("UNVERIFIED_WIDE_PAYLOAD_ABI");return 77
    devices=list(map(int,args.devices.split(",")))
    worlds=[w for w in map(int,args.worlds.split(",")) if 0<w<=len(devices)]
    if not worlds:raise ValueError("No requested world fits the supplied devices")
    args.output.mkdir(parents=True,exist_ok=True)
    q,r=2147483647,7
    moves=[]
    for i in range(r):
        a=[int(j==k) for j in range(r) for k in range(r)]
        a[i*r+i]=q-1
        moves.append((a,q))
    g=GraphDefinition.matrix(r,1,moves,[1]*r,expected_max_unique_states=1<<r)
    proof=certificate(g,compile_matrix_coordinates(g,precompress=False))
    assert proof["key_bytes"]==28
    expected=g.exact_layers(1<<r)
    env=dict(os.environ)
    for k in ("MGBFS_SEGMENT_AFFINE_PACKED","MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED",
              "MGBFS_SEGMENT_TEST_BYTES","MGBFS_SEGMENT_MAX_RANK_STATES"):
        env.pop(k,None)
    records=[]
    for world in worlds:
        for packed in (False,True):
            trial=dict(env)
            if packed:
                trial.update(MGBFS_SEGMENT_AFFINE_PACKED="matrix",
                             MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED=proof["program_digest"])
            path=args.output/f"w{world}-{'wide' if packed else 'raw'}"
            start=perf_counter()
            report=run_graph(g,path,devices=devices[:world],shards=1,
                executable=native,backend="generic",autotune=False,
                memory_backend="segmented24",segment_strategy="batch",
                _native_env=trial,**({"transport":"compact"} if world>1 else {}))
            elapsed=perf_counter()-start
            validate(report,path,expected)
            evidence=execution_evidence(report,proof)
            if packed:assert evidence is not None
            else:assert evidence is None
            records.append(dict(world=world,packed=packed,seconds=elapsed,
                layers=report["layer_sizes"],memory=report.get("segment_memory_by_rank"),
                evidence=evidence))
    (args.output/"wide-results.json").write_text(json.dumps(records,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
