"""Opt-in physical GPU acceptance; no rental or device discovery."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from multigpubfs import GraphDefinition
from multigpubfs.affine_coordinates import compile_cyclic_phase_coordinates
from multigpubfs.affine_packed import certificate, execution_evidence, PACKED_GENERATOR_REDUCTION_ABI
from multigpubfs.launch import run_graph


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--devices",required=True)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--worlds",default="1,2,3,5")
    args=parser.parse_args()
    native=os.environ["MGBFS_EXECUTABLE"]
    capabilities=json.loads(subprocess.check_output([native,"key-info"],text=True))
    if not capabilities.get(PACKED_GENERATOR_REDUCTION_ABI):
        print("UNVERIFIED_PACKED_REDUCTION_ABI")
        return 77
    devices=list(map(int,args.devices.split(",")))
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    # Different directed per-axis moves, duplicate maps and a loop.
    width=6
    start=list(range(3*width))
    moves=[start.copy()]
    for i in range(width):
        g=start.copy();j=3*i;g[j:j+3]=[j+1,j+2,j]
        moves.extend([g,g.copy()])
    graph=GraphDefinition.permutation(moves,start)
    expected_layers=graph.exact_layer_sizes(3**width)
    proof=certificate(graph,compile_cyclic_phase_coordinates(graph))
    env=dict(os.environ,MGBFS_SEGMENT_AFFINE_PACKED="cyclic",
             MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED=proof["program_digest"])
    results=[]
    for world in map(int,args.worlds.split(",")):
        if world>len(devices):
            continue
        for reduced in (False,True):
            directory=root/f"{world}-{'reduced' if reduced else 'original'}"
            started=perf_counter()
            report=run_graph(graph,directory,devices=devices[:world],shards=1,
                executable=native,backend="generic",autotune=False,
                memory_backend="segmented24",segment_strategy="batch",save_all_states=False,
                _native_env=dict(env,MGBFS_SEGMENT_REDUCE_GENERATORS="1" if reduced else "0"),
                **({"transport":"compact"} if world>1 else {}))
            elapsed=perf_counter()-started
            assert report["status"]=="COMPLETE" and list(report["layer_sizes"])==list(expected_layers)
            actual=execution_evidence(report,proof,reduced=reduced)
            assert actual is not None
            results.append(dict(world=world,reduced=reduced,end_to_end_seconds=elapsed,
                                layer_sizes=report["layer_sizes"],evidence=actual,
                                memory=report.get("segment_memory_by_rank")))
    (root/"matched-results.json").write_text(json.dumps(results,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
