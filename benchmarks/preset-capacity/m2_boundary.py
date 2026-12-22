"""One warmed old/new capacity measurement, with the same physical memory sampler."""
import json
import math
from pathlib import Path
import os
import sys
from time import perf_counter
from multigpubfs import GraphDefinition
from sampler import sample_local_peak


def graph(n, k):
    actions = []
    for swaps in ((0,), range(0, n-1, 2), range(1, n-1, 2)):
        g = list(range(n))
        for j in swaps:
            g[j], g[j+1] = g[j+1], g[j]
        actions.append(g)
    return GraphDefinition.permutation(actions, list(range(n-k)) + [n-k]*k,
        name=f"rapaport_m2:n{n}:r{k}", generator_names=["S", "I", "K"],
        expected_max_unique_states=math.factorial(n)//math.factorial(k))


def run(arm, n, k, seconds):
    from contextlib import nullcontext
    from multigpubfs import run_graph
    if arm == "new":
        from multigpubfs import open_session
        scope = open_session(gpus=2, output_root=Path("session").resolve())
    else:
        scope = nullcontext()
    def call(g, path):
        if arm == "old":
            return run_graph(g, Path(path).resolve(), devices=(0,1), memory_backend="permutation_bitmap",
                             memory_preset="max_capacity", max_seconds=seconds)
        return session.traverse(g, preset="maxmemory", save_all_states=False, max_seconds=seconds).report
    case = graph(n, k)
    data = dict(arm=arm,n=n,k=k,seconds=seconds,graph=case.digest(),
                preset="maxmemory" if arm=="new" else "max_capacity", stage="warm")
    try:
        with scope as session:
            warm = call(graph(7,2),"warm")
            assert sum(warm["layer_sizes"]) == 2520
            data.update(stage="query")
            with sample_local_peak((0,1),os.environ,interval=.005) as peak:
                start = perf_counter()
                try:
                    r = call(case,"measured")
                finally:
                    data.update(api_s=perf_counter()-start,peak=peak)
            sizes = r["layer_sizes"]
            data.update({key:r.get(key) for key in ("status","reason","backend","memory_backend",
                        "bfs_seconds","layer_sizes","orbit_full_domain_allocation")})
            data.update(depth=len(sizes)-1,reached=sum(sizes),stage="returned",
                        selected=(r.get("execution_selection") or {}).get("selected"))
            if r["status"] == "COMPLETE":
                assert sum(sizes) == math.factorial(n)//math.factorial(k)
            assert sizes[0] == 1 and all(v > 0 for v in sizes)
    except Exception as exc:
        data.update(error=type(exc).__name__,detail=str(exc)[:500])
        raise
    finally:
        Path("result.json").write_text(json.dumps(data))
        print(arm,n,k,data.get("status"),data.get("depth"),data.get("reason"),flush=True)


if __name__ == "__main__":
    run(sys.argv[1],*map(int,sys.argv[2:]))
