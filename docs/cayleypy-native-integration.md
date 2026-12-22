# CayleyPy integration

The adapter is implemented in [cayleypy_backend.py](../multigpubfs/cayleypy_backend.py), exported by [__init__.py](../multigpubfs/__init__.py), and covered by [dispatch tests](../tests/test_cayleypy_backend.py).

With an installed Linux CUDA native package ([installation](install-native-package.md)):

```python
from cayleypy import CayleyGraph, CayleyGraphDef
from multigpubfs import enable_native

moves = [[1, 2, 3, 4, 5, 6, 0], [1, 0, 2, 3, 4, 5, 6]]
definition = CayleyGraphDef.create(moves, central_state=list(range(7)))
graph = CayleyGraph(definition, device="cpu", bit_encoding_width=None)
enable_native()
result = graph.bfs(gpus=2, preset="balanced", save_all_states=True)
assert result.bfs_completed and result.num_vertices() == 5040
print(result.layer_sizes, result.output)
print(result.execution_backend, result.completed_depth, result.archived_through_depth)
```

`result.backend` identifies the CayleyPy integration. The actual computation
is recorded in `result.execution_backend`. A certified distance formula can
produce all layers without launching GPU traversal. When an archive reaches
its disk budget, only read through `result.archived_through_depth`. The
property is `None` if no complete layer was saved.

`enable_native()` explicitly installs a process-wide wrapper on `cayleypy.CayleyGraph.bfs`. Importing the package alone does not modify CayleyPy. The wrapper keeps the original method. A plain `graph.bfs()` uses the same automatic native session as `graph.bfs(preset="balanced")`. The session considers the graph, visible devices, available memory and requested output. Select `graph.bfs(preset="maxmemory")` to let the session seek a plan that can finish when memory is tight. See [capacity recovery](bfs-session.md#finishing-a-traversal-under-memory-pressure). An explicit `NativeOptions(memory_backend="legacy")` pins the direct launcher. `graph.bfs(backend="torch")` calls the original implementation; `disable_native()` restores it. Another integration replacing the method is detected rather than silently overwritten.

`device="cpu"` keeps the CayleyPy generator and start description on the CPU. The native session runs BFS on the requested GPU count. Use `gpus=1` for one GPU, or `native_options=NativeOptions(devices=(0, 1))` to specify device order. The session chooses a compatible plan automatically. Set `save_all_states=False` to skip the full archive. With the archive enabled, `result.iter_states(depth)` streams original states from a committed layer.

`NativeBfsResult` exposes exact `layer_sizes`, completion status, a report and output path. Compact state samples are separate from full retained layers. It is not a drop-in implementation of every CayleyPy `BfsResult` operation: full edges, all hashes and path reconstruction are unsupported. `backend="auto"` selects a native plan. Unsupported options and multiple starts raise `NotImplementedError` before launch. Only an explicit `backend="torch"` call delegates to the original CayleyPy method.

For repeated-label graphs, the maximum BFS depth is the eccentricity of the supplied start; the `diameter()` compatibility method does not establish the global graph diameter. It rejects INCOMPLETE runs.

One-shot `multigpubfs.bfs(graph)` is available without patching the class.

The [published dev55 run](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/0e1dec473ad82d6269dda6854a5e4a5780a7c1f8/docs/acceptance/2026-12-21-session-reuse)
used CPU PyTorch for the graph object and two RTX 3060 GPUs for the native
traversal. All 26 archived layers matched an independent enumeration.

## Repeat calls in one open session

The session keyword is available in [dev60](../README.md#run) and later.
After creating the graph and enabling native execution as above, use

```python
from multigpubfs import open_session

with open_session(gpus=2) as session:
    for i in range(2):
        result = graph.bfs(session=session, preset="balanced", save_all_states=True)
        print(i, result.layer_sizes, result.output)
```

The caller owns the session. Closing the context releases its workers.
Within the same thread and cluster context, the native wrapper also reuses
the open session when `session=` is omitted. Opening a nested session still
raises an error. A local session with `gpus=2` accepts a recovery profile
for visible devices `(0, 1)`. To use `(1, 0)`, open the session with
`devices=(1, 0)`. Cluster placement belongs to the launcher.
Supply GPU placement on the session. A conflicting device order or GPU
count is rejected. Each call produces a separate result. Use distinct
directories if passing explicit output paths.

In a [two-GPU comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/0257507/docs/acceptance/2026-12-22-session-api),
the second archived call on 362,880 states took 0.90 s with a shared
session and 7.64 s with separate sessions. The shared call ran a new BFS
using the verified communication setup and selected plan. This comparison
excludes the first call and final shared session cleanup.
