# MultiGPUBFS session API

The same session accepts a `GraphDefinition`, a schema-2 JSON file or JSON object, and compatible CayleyPy graph definitions and graphs. It accepts a public CayleyPy catalog constructor as `{"catalog": "Family.constructor", "args": [], "kwargs": {}}`. Install `multigpubfs[cayleypy]` for that adapter. Traversals require the matching Linux CUDA native runtime. Path output requires PyArrow. Use `key-info` to see which forward and bidirectional path modes the native executable supports. CayleyPy `backend="auto"` and `backend="native"` report unsupported requests and native errors directly. Use `backend="torch"` explicitly for CayleyPy's original implementation. The separate cluster Torch backend requires PyTorch NCCL on every node.

```python
from multigpubfs import open_session

with open_session(gpus=2) as bfs:
    full = bfs.traverse("graph.json", start=[0, 1, 2], preset="balanced")
    nearest = bfs.solve(
        "graph.json", start=[0, 1, 2], targets=[[1, 0, 2], [2, 1, 0]],
        direction="bidirectional", preset="balanced",
    )
    paths = bfs.solve(
        "graph.json", start=[0, 1, 2], targets=[[1, 0, 2], [2, 1, 0]],
        direction="forward", goal_mode="window", extra_steps=2, preset="maxmemory",
        max_paths=100_000, max_output_bytes=1 << 30,
    )

print(full.layer_sizes, full.bfs_completed)
for path in paths.iter_paths():
    print(path["target_index"], path["generator_ids"])
```

For repeated traversals, keep the same `open_session` context and give each
query its own output directory. With automatic tuning and
`save_all_states=False`, both presets can run the first local hash probe on
existing exact-exchange workers when every rank has a warm communicator
and passes live admission. A short probe that completes the graph can supply
the final result directly. A resource stop still triggers the usual
`maxmemory` recovery policy.

Inspect `full.report.get("execution_selection", {}).get("attempts", [])`
for `pilot_launch_mode` and `pilot_communicator_reused_by_rank` when present.
Compare end-to-end call time separately from `full.report["bfs_seconds"]`.
Worker reuse saves process startup time and can leave traversal time unchanged
or increase it.

With `save_all_states=True`, a repeated request still builds a fresh archive.
The session can skip tuning after a completed `maxmemory` traversal when
NCCL warms up and every rank retains at least its previous free memory
after subtracting reserves. The plan must pass live admission again.
A complete packed affine hash archive can establish the actual capacity
when only the legacy capacity estimate changed between pilot and traversal.
The report keeps the pilot geometry in `pilot_original_rank_geometry`.

Check `execution_selection.cache_decision.status` for `HIT` and
`pilot_selection_seconds_this_call` for time spent tuning this request.
`cache_pressure_change=COMMUNICATOR_WARMED` leaves `speed_status=UNVERIFIED`
because the old timing was measured under different memory pressure.
In one two-GPU run with 362,880 states and an archive, skipping the pilots
reduced repeat API time from 31.29 to 1.46 seconds. Native traversal times
were 0.786 and 0.752 seconds. This comparison measures reuse within a session.

Call `paths.verify_paths(cayley_graph)` to replay each saved word with the original CayleyPy graph and compare the endpoint with the reported target. Verification consumes Parquet in batches and returns the number of saved paths checked.

Large path results use numbered Parquet files in `path-parts/`, with up to 1,024 row groups per file. The report records `path_parts`, the combined Parquet byte count, and the SHA-256 of the ordered binary part digests. Small results retain `paths.parquet`. `iter_paths()` and Atlas read both layouts in order.

### Automatic device selection

In the current source, `open_session(tune="auto")` makes visible GPUs
available to the selector. For eligible local balanced counts traversals,
it can test smaller groups for fixed orbit programs. A trial can use
different devices from the final traversal. Read `result.report["devices"]`
for the final placement where reported. A proved analytic count can avoid
GPU work entirely.

- `open_session(gpus=2)` fixes the GPU count for a GPU traversal. The selector
  can still choose the ordinals.
- `open_session(devices=[3, 0])` fixes both local ordinals and their order.
- With external ranks, the launcher owns placement. A supplied count must
  match the allocated world. A session cannot replace the launcher's devices.

[The dev105 experiment](results/2026-12-28-exchange-contrast.md) measured
the same representation on four GPUs and one GPU. The later source also
considers merging ownership intervals when multiple GPUs remain necessary.
An old local transition stays local under a strict merge. The effect on
elapsed time depends on compute, memory and exchange. Only observed
placements contribute measured rates. The selector can stop before
testing every feasible group.

These changes postdate the [pinned dev91 install](../README.md#run).
The placement search described here does not cover every storage backend,
archive request, CSR traversal or path query.

### What the replay estimate knows

When a matched pilot cannot supply the final output, the selector prices
another launch. In the [dev106 traversal](results/2026-12-28-free-replay.md)
the one-device pilot fit the acquisition window. The conditional replay
model agreed with the fastest prefix. No full run of the other placements
was needed to make that decision.

Later source revisions distinguish three kinds of evidence in
`execution_selection.production_replay` when a replay comparison is available.

- With a complete certified layer histogram, `remaining_inputs` and
  `remaining_layers` are exact for the suffix beyond the measured prefix.
  The last observed frontier still needs expansion. The price of repeating
  the prefix includes setup and its measured wall time.
- A reachable orbit size fixes the input count even when the rank space
  contains holes. For XOR spans and connected transposition components,
  `remaining_layer_ceiling` can also bound the estimated number of layers.
  The selector projects relative frontier widths within that bound.
- Without a reachability proof the allocation only caps the workload.
  `OBSERVED_WINDOW` projects prior windows. Its price is conditional on
  that horizon.

These certificates do not predict throughput. Replay regret compares
conditional costs across the measured alternatives. The cost ranges
are ranges of model means, not confidence intervals or guarantees.

### Results and output paths

Traversals write exact counts for completed distance layers and bounded samples of terminal states. `layers` contains the retained layers with the full expected row count. `layer_samples` also contains partial samples. `solve()` writes `graph.json`, a receipt and the committed Parquet output. Output paths are unique unless supplied explicitly. `session.bfs()` is an alias for `session.traverse()`. Defaults go to the user state directory outside the source checkout. Pass `output_root`, set `MGBFS_ARTIFACT_ROOT`, or give a query an explicit `output` path.

`nearest` returns one shortest path to the closest reachable target. `window` emits each distinct sequence of original generator IDs through length `d_min + extra_steps` whose final state is a target. Duplicate generators remain distinct labels. Walks may revisit states and continue through a target. The empty sequence is included when the start is a target. Target indexes refer to the deduplicated target list in the receipt. `INCOMPLETE` means the configured time, output, or memory limit stopped the job. Use `completed_through_length` to identify which lengths are exhaustive. An `UNREACHABLE` result certifies that no target was reached. Bidirectional search needs exact inverse edges. Directed permutation generators provide those edges through inverse permutations. Matrix actions need a supported common domain and invertible generators for the backward search. Forward search also accepts non-invertible actions.

For nearest queries, `session.solve(graph, targets=[target], direction="auto")`
uses the same policy locally and on the cluster coordinator. It considers
bidirectional search for one distinct target and at least four distinct
non-loop successors among the first 32 generators at the start. It requires
certified inverse actions. A start or direct target found during this check
uses forward search. The check leaves every original edge label intact.
Omitting the direction enables this policy for `nearest` with
`preset="maxmemory"` and `tune="auto"` unless native path routing or placement
is explicitly configured. The report marks this choice with
`direction_selection.source="MAXMEMORY_DEFAULT"`. Other requests default to
`forward`. Explicit `forward` and `bidirectional` bypass this heuristic.
The report records `direction` and, for auto requests, `direction_selection`
with the requested and selected directions, reason and observed branching.
An analytic backend may still resolve the query without GPU traversal.

### Exact counts for binary central extensions

For full traversal with automatic tuning and `save_all_states=False`,
`analytic_central_binary` can compute layer sizes and terminal samples on
the coordinator. The report identifies the quotient dimension, central
dimension, number of noncommuting pairs and elapsed analytic count time.
`bfs_seconds=0` means no GPU expansion was needed. Use wall time for the
request. Dividing the number of states by the count time would overstate
GPU throughput.

The compiler starts with an exact affine action on the hull of the start.
For each generator it checks that the image of its linear part minus the
identity lies in a common fixed subspace. The count rule requires a
one-dimensional center, involutions and exactly one distinct nonidentity
action per independent quotient axis. Label duplicates and loops can be
ignored for these counts only.

For a support of weight h, applying the selected axes in index order gives
one phase at distance h. If two selected axes do not commute, swapping
them when adjacent gives the other phase at the same distance. Otherwise
an axis outside the support that fails to commute with a selected axis
can bracket that move, giving distance h+2. If every selected axis is
isolated, one extra equal pair cancels, so changing phase requires a
four-step commutator. If every pair commutes the other phase is unreachable.
The implementation counts independent supports by connected component
and decodes the requested terminal states back to original coordinates.
It declines this plan if enumeration or certification exceeds its budget.

Archive and path requests retain their own output requirements. A GPU plan
may also use transformed coordinates with a common owner for all phases.
Each phase still has a distinct state ID.

```bash
python -m multigpubfs run graph.json results/traversal --gpus 2 --preset balanced
python -m multigpubfs run graph.json results/paths --gpus 2 \
  --targets '[[1,0,2],[2,1,0]]' --direction bidirectional --goal-mode window --extra-steps 2
```

If the native window phase cannot reserve host RAM or disk before
creating its output, both presets preserve the completed nearest proof.
Inspect `d_min` and `nearest_witness` for the distance and one shortest
word. The window is `INCOMPLETE`, with `completed_through_length` set
to null. A witness alone does not certify that all shortest words were
written. For a cluster, `native_path_admission.host_refusals_by_rank`
identifies which ranks refused the reservation.

## Explicit CSR graphs

For repeated queries, keep the same session open. On two GPUs, automatic
packet sizing recognizes adjacency already loaded by the same workers.
It caps the next batch at the previous admitted size and accounts for
current free memory without subtracting the resident payload twice.
The native runtime validates shard contents again and can evict a snapshot
under pressure. Check `csr_resident.shard_reused` in each rank report.
Include setup time when comparing end-to-end query latency.

Use `traverse_csr()` for a directed graph stored in outgoing CSR shards. The native CSR path takes one SHA-256-pinned MGCSR1 file per selected GPU. The contiguous shard intervals cover vertex IDs `0` through `vertex_count - 1` and determine GPU ownership. Each rank validates and streams its own shard.

```python
from multigpubfs import CsrDataset, open_session

dataset = CsrDataset.from_csr(
    adjacency.indptr, adjacency.indices, "csr-input", shards=2,
)
with open_session(gpus=2) as session:
    result = session.traverse_csr(dataset, root=0, save_all_states=True)
    print(result.layer_sizes)
    if result.archive_through_depth is not None:
        for vertex_id in result.iter_ids(result.archive_through_depth):
            print(vertex_id)
```

`result.completed_through_depth` reports the last complete BFS layer and `result.archive_through_depth` reports the last complete layer on disk. Vertex IDs within each layer are unordered. Omitting `save_all_states` gives counts without writing vertex IDs. Compatible local calls can share the session's native rank processes. A single GPU takes one shard spanning the whole domain and delivers vertex IDs directly to its local bitmap. Multiple local GPUs use the native weighted Dense Push path and compact peer packets.

To smoke-test the single-GPU path, run this with one visible CUDA device and a matching installed native bundle. The nonzero root has a row that spans several CSR tiles. The graph also includes duplicate edges, self-loops, a sink and an unreachable vertex.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from multigpubfs import CsrDataset, open_session

with TemporaryDirectory() as directory:
    base = Path(directory)
    ids = [1, 0] + [4, 0] * 2500 + [2, 1, 4]
    dataset = CsrDataset.from_csr([0, 2, 2, 5003, 5003, 5005], ids, base / "csr", shards=1)
    with open_session(gpus=1) as session:
        result = session.traverse_csr(dataset, root=2, output=base / "result", save_all_states=True)
    assert result.status == "COMPLETE"
    assert result.layer_sizes == (1, 2, 1)
    assert result.archive_through_depth == 2
    assert [set(result.iter_ids(depth)) for depth in range(3)] == [{2}, {0, 4}, {1}]
    assert len(result.rank_reports) == result.rank_reports[0]["world"] == 1
    memory = result.rank_reports[0]["segment_memory"]
    assert memory["dense_local_direct_action"] == "csr"
    assert memory["remote_nccl_send_calls"] == 0
    assert memory["batch_route_scratch_bytes"] == 0
```

`adjacency` can be a SciPy CSR matrix. The converter accepts indexable integer sequences, writes to a new directory and divides source rows evenly. Use `CsrDataset.from_files(["rank-0.mgcsr", "rank-1.mgcsr"])` to read and hash prepared local files. Supplying existing `CsrShard` descriptors avoids an extra read of the graph data in Python.

With the device adjacency ABI, each rank tries to keep its offsets and destination IDs in VRAM after allocating the BFS working set and preserving the native memory reserve. Otherwise that rank reads its shard in bounded host tiles. Both placements preserve the same owner intervals and exact results. The native rank report records the selected placement in `segment_memory.packet_transport.csr_adjacency`. Set `MGBFS_SEGMENT_CSR_ADJACENCY=host` or `device` for a controlled comparison. `device` requires admission on every rank. An explicit host sender filter requires the host placement.

With two GPUs and the default packet settings, automatic tuning considers
direct GPU claims on mixed shards with at least 4,096 edges and at least
75% local endpoints. Each GPU checks its own adjacency and scratch budget.
The `fused_remote_only` path classifies each actual destination, merges local
claims into the owner's bitmaps and compacts only remote IDs for delivery.
The planner selects the standard route for small, fully local or remote-heavy
shards and when the device route lacks ABI or memory support. An explicit
request for an unsupported route fails before execution.
Inspect the per-rank `csr_adjacency` record for the actual fill mode and
selection reason. Setting `tune="off"` disables automatic route selection.

The experimental `MGBFS_SEGMENT_CSR_LOCAL_CLAIM=mixed` mode requires resident
device adjacency, multiple ranks, the stock partition, no sender filter, and
ordinary Dense visited/frontiers without a per-rank capacity cutoff. It resolves
bounded CSR edge windows cooperatively on the GPU. Local endpoints claim the
same visited/frontier/counter as received packets; only remote endpoint records
are scattered for delivery. Local discard keys still participate in the bounded
radix step. No endpoint payload returns to the CPU. `LOCAL_CLAIM=1` retains the
earlier whole-local-slab path. An incompatible
explicit `mixed` request fails before claims rather than silently using another
mode. Receipts identify `fused_split_local`, all local edge attempts (including
duplicates), and separately removed remote duplicates. On the pinned `646f291`
two-RTX-3060 comparison, all 13 complete layers of the 98,305-vertex mixed-row
fixture were exact. Native BFS took 1.021412 s with the control and 1.135861 s
with `mixed`, with unchanged physical peaks. This does not establish a speed or
memory benefit; `mixed` remains opt-in. The [paired receipt](https://github.com/TryDotAtwo/MultiGPUBFS-archive/blob/9a6c890edb515c788e9943aacfa8e9c6b6639992/docs/acceptance/2026-12-13-completed-affine-storage-csr/README.md)
preserves the input, timing scopes and build identity.

For the two-rank device-resident CSR route with one remote peer, the runtime
can admit an edge window of up to 32,768 entries. A parent prefix still
contains at most 4,096 rows. The larger window requires matching native
support and enough memory on each rank. Starting with dev65, if the
edge-based target exceeds one rank's available memory, the selector halves
the window until it fits or reaches the standard batch. For example, a
requested batch of 32,768 corresponds to a 16,384-entry compact queue
before native admission on two ranks. The requested batch in `launch.json`
is a planning limit. Inspect `admitted_batch` and
`actual_queue_capacity` in the rank reports. On the
[98,305-vertex mixed CSR graph](https://github.com/TryDotAtwo/MultiGPUBFS-archive/blob/7e578591053ea1eff5226ebe4fed71fce46207bd/docs/acceptance/2026-12-17-public-bfs-3060/README.md#automatic-csr-windows-for-one-remote-peer)
it reduced submissions from 3,028 to 385 on two RTX 3060 GPUs.

When the entire resident shard has verified local destinations, the GPU can
claim those edges directly. Inspect `csr_local_direct_edges` and
`rank_route_candidates` separately. A mixed shard still needs routing.
[Observed timings and workload](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/da4067f0485f59e348a17ddf267b9b27129c983c/docs/acceptance/2026-12-17-complete-product-and-local-3060).

With automatic tuning, a compatible two-rank route can also combine
small remote windows into one packet after observing the savings on a
committed layer. See `csr_packet_batching_selection` for the number of
layers that used batching. Setting `MGBFS_SEGMENT_CSR_PACKET_BATCH=0`
disables it. The [paired run on that graph](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/d1f7be512d9c0af37d75832385d210fd024094be/docs/acceptance/2026-12-17-csr-remote-batching-3060)
reduced send calls from 385 to 87 with identical vertex payloads.

With `segmented_explicit_csr_resident_v1`, local and external sessions can retain
one verified device CSR shard and its locality index per rank across calls to
`traverse_csr()`. By default each query checks the pinned inputs again and starts with
fresh visited bits, frontiers, packet identity and output. Changing the graph,
device layout or working geometry invalidates the snapshot. Switching to a
different search releases it before admission. Older bundles and
`MGBFS_CSR_RESIDENT=0` use detached processes.

For repeated roots on a **local Linux session**, opt into an immutable
host copy when the workers support `segmented_explicit_csr_sealed_snapshot_v1`.

```python
frozen = dataset.session_snapshot(max_bytes=17 << 30)
with open_session(gpus=2) as session:
    first = session.traverse_csr(frozen, root=0)
    second = session.traverse_csr(frozen, root=1)
    print([rank["csr_setup"]["sealed_snapshot_reused"] for rank in second.rank_reports])
```

The example assumes two shards and two valid roots. The cap covers all
MGCSR file bytes together. Allow extra host memory for page rounding,
the operating system and other workspace. Each worker copies its shard
into a Linux memfd, seals it against modification and verifies its
full SHA-256 and structure before first use. Repeated calls use that
verified file even if the original payload changes. Keep the original
files and headers available for preflight and fresh captures. Changing
the dataset or cap, using a regular CSR request, releasing the workers
or closing the session discards the copy. A fresh capture again requires
the pinned SHA-256. Device adjacency reuse is independent of this host
copy. Detached launches and external clusters reject this option.

All external ranks must agree on resident operation before starting. The
report exposes `csr_resident_workers`, `rank_worker_pids`, `rank_worker_sequences`
and `rank_worker_cache`. Inventory checks also consume worker sequence numbers.
For actual data reuse, inspect `csr_resident.shard_reused` and
`csr_resident.device_payload_upload_bytes` in each rank report.
In a [two-root comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/49440036a27691c53fc2fa9d83c1465a391d8757/docs/acceptance/2026-12-17-resident-csr-and-path-3060#reuse-across-external-csr-ranks)
the resident session reused the same workers and uploaded zero adjacency bytes
after warm-up. Both calls together took 1.34 s versus 4.20 s including setup.
The native traversal sum rose from 83 to 93 ms.

Before each resident query, the worker measures free VRAM and retains the
snapshot only if the previous mandatory constructor's measured peak plus
the current reserve still fits. Otherwise it releases the snapshot and
reads free memory again. Automatic adjacency admission can then select
bounded host-file reads. See `csr_resident.admission` for the decision.
The bound applies to the same plan. Subsequent allocations still depend on
concurrent memory use. A failed rank retires the whole worker generation.

The `599dfaf` run on two RTX 3060 GPUs verified repeated queries with zero
adjacency upload, cancellation and a complete next query on the same workers.
In a [separate run under asymmetric memory pressure](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/3437ad210915836e611c0057e5a6fda64bb59b92/docs/acceptance/2026-12-17-projected-archive-3060#resident-csr-under-asymmetric-pressure),
rank zero evicted its snapshot, read from the host file and uploaded the
shard again after pressure was removed. Rank one kept its snapshot.
All three requests returned all 11 exact layer sets.

For a preallocated cluster, use the [cluster launcher](#existing-gpu-allocations) with one rank per GPU and one shard descriptor per global rank in rank order. Stage each immutable MGCSR1 file at its descriptor's absolute path on the owning rank's node. A shared mount can supply these paths, or each node can hold just its assigned files. Construct `CsrDataset(vertex_count, shards)` from the prepared `CsrShard(path, source_begin, source_end, edge_count, sha256)` descriptors when only the owners have those files. The owning rank checks its file against the pinned SHA-256. Cluster CSR requires a matching native bundle on every rank and a reachable packet control address. For `save_all_states=True`, pass `output` on a writable filesystem mounted at the same absolute path on every node. Each rank writes its own files there and `iter_ids()` can read committed layers after session close. Counts-only runs transfer rank metadata and work with separate local disks.

MGCSR1 uses little-endian `u64` words. Its eight-byte magic `MGCSR1\0\0` is followed by the domain size, source start, exclusive source end, and edge count. Then come the source rows' `vertex_count_in_shard + 1` offsets and the destination IDs. The first offset is zero and the last is the edge count. Duplicate edges and self-loops are valid.

## When maxmemory can return a completed pilot

For automatic counts requests without a full state archive, a complete
first local reference can satisfy the query immediately. A nonresident
reference can supply the verified counts regardless of elapsed time.
A resident reference must show communicator reuse on every rank,
with matching launch geometry and the admitted batch and queue sizes
for every worker. The session verifies
the graph, terminal file and rank geometry before publishing.
An incomplete traversal still needs capacity recovery.
On [two RTX 3060 GPUs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/9a15e3e/docs/acceptance/2026-12-21-counts-resident),
this reduced seven launches to one for 33,554,464 states. API time fell
from 49.65 to 2.56 seconds. The traversal itself took about 1.85 seconds.

[Later calls](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/c59c116/docs/acceptance/2026-12-21-counts-replay)
can reuse the admitted recipe after checking the live devices and memory.
Each call executes a fresh traversal. Its comparison remains UNVERIFIED.
Production workers do not need to repeat pilot-only communicator metadata.

When full runs agree on layers but their memory baselines cannot be
compared, the local selector can return the retained ordinary result
as `COMPLETED_UNRATED_LOCAL_PILOT`. It skips storing a performance profile.
A reference to the same pilot in two rounds counts as one execution.

When several candidates finish, local and cluster selection can publish
the actual winner of a full-work comparison. The coordinator checks
the matched layers, timings, physical memory evidence and selected
launch. The retention budget for these comparisons is 64 MiB across
local output files or serialized external rank reports. If the winning
output was not retained, the selected plan still needs to run.
A prefix, a cached timing and a mean over multiple launches cannot
replace a complete result for the current request.

Inspect `execution_selection.production_result_source` for
`COMPLETED_LOCAL_PILOT`, `COMPLETED_EXTERNAL_PILOT`,
`COMPLETED_MEASURED_PILOT` or `COMPLETED_EXTERNAL_MEASURED_PILOT`.
A completed first pilot proves the result without establishing that
the chosen algorithm was fastest. In the [two-GPU comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/53ac376f0563daec1b18ace3d083b50a998e3449/docs/acceptance/2026-12-21-counts-held),
the warm first-pilot rule reduced API time from 110.42 to 1.15 seconds
on 8,388,640 states. Native BFS took about 0.44 seconds in both cases.

## Memory, tuning and repeated work

[Optional completion and live pilot decisions](committed-pilot-pricing.md)
describe the timing model, phase sensitivity and separate costs of
continuing a running worker and starting over.

After a resource stop, segmented nearest search with `maxmemory` can
place parent links in mapped host RAM if every rank supports
`path_parent_host_v1`. The planner divides a shared node allowance among
the ranks and simultaneous search directions, reserves the hash index
budget first and limits parent links to the remaining share. A replay
records the requested allowance per arena. Native memory geometry reports
`path_parent_mapped_host_peak_bytes` for actual allocations. This applies
to the preliminary nearest search for a window query. The subsequent
enumeration still needs its labelled edge history and disk budget.

In `execution_selection`, `selected_rank_geometry` describes the requested plan. Runtimes that report actual queue sizes also expose `selected_admitted_queue_capacities` and `production_admitted_queue_capacities` in rank order. A change in these capacities invalidates the geometry comparison even when the admitted batches match.

When an automatic session switches between `balanced` and `maxmemory` after a segmented or bitmap traversal, workers release idle traversal storage before checking available memory. The communicator and workers stay warm. The session records the previous preset in `session_policy.released_idle_storage_from_preset`. Repeating the same preset can reuse its arena on a profile hit.

For automatically sized balanced queues on certified cyclic coordinates, each source needs at most one layer of labelled transitions. The queue cap uses the largest owner’s domain times the original generator count. A smaller native memory limit still applies. Explicit settings and the separate `maxmemory` capacity limit keep their existing semantics.

The same domain certificate also bounds the ordinary balanced HASH and queued bitmap trials. These use the entire domain times the generator count because a single source can own every parent under a different partition. This limit applies to the queue only. Scratch, context and history memory still require live admission.

Traversal uses native segmented storage and live GPU admission. `balanced` uses bounded same-graph pilots when a compatible cached profile is unavailable. `maxmemory` considers compact layouts and may select a lossless permutation bitmap when its domain fits the budget. The selector records its same-backend 4× pilot result in `autotune.capacity_slowdown` and exposes it as `same_backend_pilot_slowdown_status`. A measured speed ratio applies to the configurations and graph range in its receipt. The independently selected presets can use different backends, so a same-backend pilot leaves their comparison unverified. `tune="off"` skips performance pilots. `tune="full"` allows the larger existing startup search.

The returned `result.api_seconds` includes discovery, pilot selection, execution,
coordinate restoration and writing the local result. It excludes session
creation, prefetch before the call and optional Atlas upload. For physical
basis construction and comparison limits see [physical basis selection](physical-basis-selection.md).

With `tune="auto"`, a positive caller limit also bounds automatic selection.
Discovery and handoffs preserve its original deadline. An unlimited request
has no fixed selection allowance. The control protocol still bounds a missing
response using the native query timeout and the number of possible calls.
This watchdog does not estimate traversal time. Matched, non-censored
balanced prefixes can also price the avoidable cost of a fresh traversal.
The selector considers both a stable pace and a change to the last measured
pace, allowing for fixed work per layer and work per expanded state. It uses
the full address domain as an optimistic workload scenario. It skips a fresh
cohort that costs at least that much even at the cheapest measured wall.
Capacity, archive and recovery controls keep their own admission contracts.
The [pilot policy](committed-pilot-pricing.md) describes how admissible
controls, useful work and retained results affect the depth and the number
of fresh launches. Small graphs and usable cached profiles can finish selection earlier. Required native startup and worker teardown have their own deadlines. On a cluster catalog miss, the coordinator can try smaller source batches on the admitted segmented backend and transport. Trials run in separate native processes using each rank's physical free VRAM and cold reserve. The selector compares the same committed BFS prefix and admits any selected batch again for the resident workers. A plan with a confirmed pilot prefix can run without a speed comparison. A failed or untested default cannot replace a measured plan after an inconclusive comparison. A refusal raises `NativeSelectionError` with its reason and the candidate evidence in `.selection`. Every trial process must exit before the next trial or production can start. Count-only `balanced` execution trials without a certified layer forecast can request a collective stop ahead of the wall deadline. The selector compares committed layers after receiving reports from every rank. The trial receipt measures a cold batch comparison for its reported prefix. After a complete run confirms that prefix and the measured batch geometry, the same cluster session can reuse the selection. It runs fresh admission against current memory and reports `REUSED_MEASURED_EXTERNAL_BATCH_PROFILE` when it skips the pilots.

With multiple GPUs and no eligible ranked or orbit candidate, the same portfolio can compare segmented hash configurations with different logical shard counts and source batch sizes. It derives these candidates from the live graph admission and compares them within the existing startup budget. Ranks verify the requested geometry before a candidate can enter the timing comparison. Production rechecks admission for the selected geometry.

For local and external layer counts, automatic `balanced` tuning can stop
after two fresh, complete coordinate layouts have produced identical
layers. Compare the cheapest observed setup and return cost among
comparable full launches with the cost of the best eligible traversal.
If the former covers the latter, even eliminating that traversal would
only break even at the observed minimum price. Future launches may cost
less. This decision prices one request. A cached result needs no launch.

The new layout needs the same generation, controls and geometry, plus a
measured improvement both after startup and over the entire native BFS.
A contradictory result can leave the canonical layout as the valid
comparison against a completed reference. Deferring the reference
requires a winning layout pair on the smallest certified domain.
If the reference timed out, the complete winner must also beat the time
already spent on its matching committed prefix. No full time is inferred
from a timeout. See `coordinate_layout_comparisons`, `completed_layout_screen`
and `screening_deferred_candidates`. Archive requests and `maxmemory`
keep their own rules.

When every candidate in a `maxmemory` screen reports a verified capacity
stop at its committed depth, the selector records
`final_round_skipped="ALL_PILOTS_CAPACITY_STOPPED"`. It keeps the receipts
for production recovery and leaves relative speed unverified. A timeout,
an untested candidate or an inconsistent depth cannot trigger this shortcut.
Production still checks available memory before allocating its own arenas.

For a wide counts portfolio with a measured, reusable complete winner and
all its controls, the allowance for a new finalist uses the winner's native
time plus the largest measured launch overhead on the same complete graph.
The original selection deadline still applies. The timing limit in
`screening.finalist_budget` excludes cleanup after a deadline.
See the [installed-package comparisons](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/507921e116b1417c23c4844a171dcac876a8bdcb/docs/acceptance/2026-12-17-bounded-search-3060)
for the historical launch order and per-trial time limit.

For a local full comparison, the session can return the winning
pilot's own output. It holds up to two complete coordinate results until
the winner is known. The graph, committed counts, terminal file digest
and executed plan must match before publication. Look for
`production_result_source="COMPLETED_MEASURED_PILOT"` in
`execution_selection`. The native time is already included in the pilot
interval. A later profile hit starts a new traversal.

For eligible affine counts programs, [contiguous owner intervals](affine-owner-intervals.md)
can reduce communication while preserving the original basis. The
selector checks the proposed map and measures it against cyclic owners.
The crossing bounds alone cannot select a faster layout.

An affine change of basis can shorten the direct transition program. When
the GPU count is a power of the field size, the layout keeps the low owner
digits fixed. Other counts can use a cyclic layout with the V2 capability
on all ranks. For transformed rank `r` and world size `P`, the logical
owner is `r % P` and the local row is `r // P`. This can move a state
to a different GPU and increase traffic. The selector compares the complete
transition and exchange against the original basis. The certificate binds
the basis, inverse and world size. The hull size bounds the allocation,
while the sum of the completed layers gives the number actually reached.

For left matrix actions with a common composite modulus `2 <= q < 2^31`,
Dense can use `matrix-residue-v1`. The compiler starts with entries changed
by a generator at the seed and follows nonzero dependencies modulo `q`.
All remaining entries stay fixed. The rank stores the `r` variable entries
of `X - X0` as base-`q` digits. The `closed-modular-box` certificate in
`bitmap_affine_coordinates` bounds storage by `q^r`. It makes no claim
that every code is reachable, even for translations.

This requires `bitmap_dense_matrix_residue_v1` on every rank, a canonical
start of at most 64 entries and `(q - 1) * sum(abs(row)) <= INT64_MAX`
for every original generator row. The domain size must fit in `u64` and
the transition program in 8,192 words. The ABI supports direct Push with
cyclic ownership and three bitmap planes. It decodes the full matrix for
output. A separate column projection retains its own reconstruction
certificate when present.

The segmented Batch hash can use the same closure when a scalar Dense
rank would overflow. The automatic candidate
`hash_affine_packed_matrix-residue` requires the separate CUDA capability
`segmented_affine_packed_residue_v1`. Each variable entry takes
`ceil(log2(q))` bits. The exact key occupies 1 to 24 bytes. The hash
selects a bucket and equality compares all key bytes. Updates use modular
products and sums on the original digits, with no field division.
The fixed coordinates are restored on output.

For example, three variable entries modulo 15,900,003 require a 9-byte
key. A dense array for the whole box would need more than 64 address
bits. The packed hash allocates space as states are discovered.
With `maxmemory`, the selector can combine this representation with a
host-mapped index when the per-rank host budget allows it. The candidate
then ends in `_mapped`. Index space, transfer buffers, and scratch still
count against their respective budgets. Key width alone cannot predict
the peak or whether the traversal will finish.

If the variable entries move together, `matrix-residue-span-v1` can
reduce the domain further. For example, from `(0,0,1)` the moves
`(x,y,1) → (2x+b,2y+3b,1) mod q` keep `y = 3x mod q`. The projected rank
has one digit and the decoder reconstructs the second entry. The compiler
closes all seed displacements under all generator matrices and uses only
pivots coprime to the modulus. It verifies the lifted shifts and linear
maps before offering the smaller direct Push plan. A nonzero remainder
without a unit pivot excludes this candidate. The box is evaluated
independently. The new plan needs `bitmap_dense_matrix_residue_span_v1`
on every rank. Its `closed-free-submodule` certificate bounds the domain
even when the reachable set is smaller.

### Quadratic state export

For a common modulus `3 <= q < 2^31`, the planner also checks whether one
entry determines the others by quadratic polynomials. For example, the
two moves indexed by `b = 0, 1` sending `(x,y,1)` to
`(2x+b,4y+4bx+b,1) mod q` preserve `y = x² mod q` from `(0,0,1)`.
The `matrix-quadratic-v1` plan stores a rank in a domain of size `q`.
Direct Push computes the new rank and the archive decoder restores all
original entries. Each rank needs `bitmap_dense_matrix_quadratic_v1`.

The compiler probes up to 32 states for a pivot with offsets 0, 1 and 2.
If these fail and all ranks support `bitmap_quadratic_unit_steps_v1`,
it also tries offsets 0, h and 2h for a step invertible modulo q.
The variable change z = h*t then covers all residues. The compiler
converts the decoder back to the original pivot so GPU ranks stay unchanged.
For each entry it proposes `origin + a*z + b*z*(z-1)`. It checks the
original arithmetic for overflow and verifies every labelled action
against the decoded affine rank update at those three offsets. Each
difference is quadratic, so its first three values determine all its
values by finite differences, including for even moduli. The certificate
proves closure. Only the traversal establishes which ranks are reachable.

To run the example with full state export, choose an unused output directory
with space for 768 MiB of state data plus metadata and working files.

```python
from pathlib import Path
from multigpubfs import GraphDefinition, open_session

q = (1 << 25) + 32
graph = GraphDefinition.matrix(
    3, 1, [([2, 0, b, 4*b, 4, b, 0, 0, 1], q) for b in (0, 1)],
    [0, 0, 1], generator_names=["double", "double + column"],
)
root = Path("quadratic-run")
with open_session(gpus=2, output_root=root / "session") as session:
    result = session.bfs(graph, preset="maxmemory", save_all_states=True,
                         output=root / "target")
    print(result.report["status"], result.layer_sizes)
    for row in result.report.get("segment_memory_by_rank", []):
        print(row.get("rank"), row.get("bitmap_coordinate_codec"))
```

Each word appends binary digits to zero modulo `q`. At depth `d > 0` the
new values of `x` fill the interval `[2**(d-1), min(2**d, q))` until
exhaustion. A complete traversal therefore ends at depth 26 with 32 new
states. The [two-GPU comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/58ae8e6/docs/acceptance/2026-12-20-quadratic)
checked every exported state. With 510 MiB free per RTX 3060 at setup,
both ranks selected the quadratic codec and completed the traversal in
12.045 native seconds. The earlier build stopped at depth 24, so the
comparison establishes a capacity gain only. The example leaves memory
pressure to the environment and may select a different plan.

### External pilot reuse

Compatible segmented `balanced` count pilots in an external session use the
same rank processes. Each launch has its own request, output and packet
identity. Before another pilot, the coordinator collects live memory and
the native workers agree on the communicator generation. See
`execution_selection.external_trials` for each worker's PID, sequence and
cache hits. A failed generation requires retirement acknowledgements from
every rank before another launch. A retained worker alone does not prove
that its communicator or allocation was reused.

After a successful collective inventory refresh, rank zero can also run
the next `graph-plan` in its idle worker. The planner receives the ordered
inventory from every rank, including remote devices with repeated local
ordinals. The first trial and trials after retirement use standalone
admission. In `external_trials`, compare `admission_worker_pid` with the
previous rank-zero worker and inspect `admission_seconds` separately from
the BFS time. A resident planner timeout aborts the generation.

When a complete external `balanced` counts comparison favors the product
prefilter, saturated transfers alone need not trigger three additional
ownership trials. The selector records `joint_delegation_deferred` for
an unfavorable transfer comparison or an unconfirmed gain on the busy
layers. A positive result from delegation does not establish how much
migration could save. For a complete comparison, `joint_probe_cost`
multiplies the observed startup range by the number of fresh members of
the joint comparison. If even its lower estimate consumes the incumbent
traversal, that optional group is deferred. This forecast leaves the speed
of the skipped plans unknown.
[Two-rank measurements](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/6f143b33f6d0a9d04e48d69072da2bd10e71a6ca/docs/acceptance/2026-12-18-resident-coordinator)
include both the skewed and even workloads.

Each sampled pilot rank also records `nvml` in `external_trials[].ranks[]`.
It includes the device baseline, highest polled usage in bytes, sample
count and status. A worker may reuse memory already present at the start
of the pilot (`NO_INCREASE`). Zero polls yield a null peak. Partial samples
remain diagnostic and cannot establish a physical memory saving.

When an external balanced reference pilot times out, a competing ranked
plan that completed the entire graph can supply a `VERIFIED_FULL_PILOT`.
Reuse requires the same layer counts in production, a matching operator
and geometry on every rank, and fresh memory admission on the next call.
Relative speed remains `UNVERIFIED`. A rank failure cannot supply this
timeout witness.

For measured Compact HASH profiles, the measured and production runs must agree on the live owner cut points. A cluster cache hit can replay the confirmed cut points using the original capacity weights. `production_cache_owner_pin_status` reports whether the runtime accepted those weights or recomputed the map. A changed map invalidates the cached performance comparison.

For `save_all_states=True`, the same external session can reuse a measured plan after a complete export confirms its layers and geometry. Each call writes a new archive. The selector checks the output filesystem and quota on every rank, accounts for possible shared storage, and repeats native memory admission. See `execution_selection.cache_decision` and `execution_selection.reused`. A disk check measures available space at launch. Other writers can still consume it during the run.

For a small local `balanced` request, the first pilot may finish the entire
graph. The selector can publish its verified output directly with
`production_result_source="COMPLETED_LOCAL_PILOT"`. With `save_all_states=True`
this requires a complete archive on the output volume, relative paths for
every rank and a readable initial layer matching the start. The archive
moves as one directory. Relative speed stays unverified.

For local and external `balanced` layer counts, the selector can try a
mixed-radix or certified direct Push plan first when it can retain the
answer and the plan requires no comparison control. If this first pilot
finishes the full BFS and its overhead is at least the native traversal
time, the session can publish it immediately. It checks the graph, terminal samples, counts, executed codec,
rank geometry, batches and queues. Look for `first_direct_probe` and
`LOCAL_DIRECT_COUNTS_SETUP_DOMINATES` or `EXTERNAL_DIRECT_COUNTS_SETUP_DOMINATES`
in `execution_selection`. The result is complete. Relative speed remains
`UNVERIFIED`. A local counts pilot can also use the live worker group.
If every rank confirms communicator reuse, `LOCAL_RESIDENT_DIRECT_COUNTS_COMPLETE` allows publishing the
same verified result even when setup is cheap.

An automatic local `balanced` export can also retain the first certified
direct Push traversal when setup costs at least as much as traversal.
`LOCAL_DIRECT_ARCHIVE_SETUP_DOMINATES` requires a complete archive on the
destination filesystem. Each rank must match the admitted geometry and
the published layer sizes. A time limit, a partial archive or a failed
write cannot qualify. The result carries no comparative speed claim.
With a compatible warm multi-GPU group, the first direct export can reuse
the communicator. `LOCAL_RESIDENT_DIRECT_ARCHIVE_COMPLETE` requires all
ranks to confirm reuse.

If the bounded startup traversal checked every edge (up to 12,000)
and exhausted the graph, the engine can run the admitted reference
directly (`SMALL_EXACT_GRAPH`). For an eligible fresh local export on
multiple GPUs, it can instead use the existing workers for a single
full native pilot (`SMALL_NATIVE_COMPLETE`). The report records
`STARTUP_EDGE_SET_EXHAUSTED` and the deferred candidates. Confirm
`pilot_launch_mode="resident"` in the attempt. The first use of the
communicator on a resident worker can still be cold. Paired archive pilots
sharing workers still require warm ranks. The reference supplies
layer counts for verification. The native traversal produces the archive.

For larger permutation graphs, the local automatic `balanced` selector
can also run the first reference archive on cold workers when the
position orbits and symbol counts certify a small domain. Each rank
must confirm the full cold reserve of at least 2 GiB and pass memory
admission. The actual trial initializes communication and retains its
depth and time limits. Unlike an exhausted CPU traversal, a domain bound
does not establish the last layer. The engine keeps other candidates
available and can publish only a confirmed archive. In the
[cold worker comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/616a729/docs/acceptance/2026-12-22-cold-archive),
both ranks reported `pilot_communicator_reused_by_rank=[false, false]`
and the first trial completed all 46 layers.

A completed cold archive trial can also supply communication evidence
for a later local balanced export. This applies to segmented exact
exchange when every rank sent data. The session retains one such record.
It matches the graph and start, runtime, device order, communication
settings and index limits. Every worker must still belong to the same
generation and confirm a warm communicator. A miss leaves the ordinary
communication check in place.

Look for `communication_preflight.source="COMPLETE_RESIDENT_ARCHIVE"`.
This records a live check of a previous exchange. It supplies no new
NCCL allocation measurement. Production still needs memory admission
and runs a fresh BFS. See the [graph and preset switch comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/88ef5dd/docs/acceptance/2026-12-22-exchange-reuse).

A repeated local `balanced` query can readmit a proven plan before compiling
the full catalog. Check `execution_selection.cache_decision.selected_only`
and `catalog_rebuilt` for that decision. A hit still performs a new traversal.
With `save_all_states=True` the previous archive must have been confirmed
on the same filesystem. The session checks current free space, admits the
GPU plan again and verifies per-rank disk quotas for hash storage. Each call
writes its own archive. A recipe that fails production confirmation is evicted.

### Finishing a traversal under memory pressure

Use `balanced` for time to solution. A native storage stop after launch
returns the last committed prefix. With `maxmemory` and automatic selection,
a confirmed storage stop can trigger another admitted storage plan on the
same devices. The goal is to complete a graph that exceeded the first
plan's capacity. Saving bytes on two complete runs measures a separate effect.

In a warm local session an isolated pilot can need more VRAM than the
running NCCL group. For automatic balanced requests, if the cold reserve
alone exceeds free memory on a rank, the selector can launch the already
admitted reference on the same compatible workers. The report includes
`resident_admission_by_rank` and the pilot skip reason. Live production
checks still apply and no speed comparison is cached.

For a bounded local `balanced` archive, the first segmented probe can
use the idle session workers. The all-peer NCCL check and the graph
prefix run before the archive arena is retained. Reuse requires the
same healthy group and compatible settings. The next request still
checks memory and archive space. Inspect `rank_worker_pids` and
`communication_preflight.cache_hit` separately from profile reuse.
In a [two-GPU archive session](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/bac08c033c55444a4160ccede9bffdd740ded9dc/docs/acceptance/2026-12-18-resident-archive)
the repeat took 1.03 s instead of 5.30 s and the first request took
9.26 s instead of 8.81 s.

For automatic permutation traversals, both presets check whether a position
component follows another one under every generator. The coordinator
checks a bijection of positions that commutes with each labelled move
and a fixed mapping of the retained start symbols to the removed symbols.
These two checks imply reconstruction after every word, even when several
distinct retained symbols map to the same output label. Local and external
workers receive the reduced graph. The public graph, samples and archived
rows keep their original coordinates. The proof appears under
`native_traversal_coordinates` with kind `synchronized_permutation`.
With `save_all_states=True`, use `iter_states(depth)` to decode schema 2
archives. The raw rank files hold only the retained coordinates.

The coordinator can also merge individual positions within a single
component. Starting with the seed symbols, it splits each class whenever
two positions read different classes under any generator. At convergence
each labelled gather induces a permutation of classes. All positions in
a class therefore agree after every word. A partial refinement never
authorizes a merge. The coordinate proof records these equalities in
`equal_positions`. The reader verifies older block-only proofs against
the original block projection. Path queries check all targets against
the equalities before reducing them.

For an action with a nontrivial orbit, the planner also elides components
whose seed symbols are all identical. This includes isolated positions.
Every generator stays within each component, so the decoder restores the
constant values from the coordinate proof (`constant_positions`, schema 3).
An action that becomes a loop still has its original label. A target with
a different constant disables this projection for the path request.

For automatic `maxmemory` traversal, the coordinator can factor a matrix start
as `X = X[:, J] C`. Each generator multiplies on the left, so the same
reconstruction applies at every depth when the arithmetic certificate holds.
The native ranks store and exchange the selected columns. The coordinator
restores the original graph and terminal samples before publishing the result,
including a retained prefix after a failed retry. The report records the
projection in `native_traversal_coordinates`. Rank receipts describe the
actual compact graph. Explicit plans and Registry profiles keep the original
representation.

With `save_all_states=True`, a certified projection writes only the independent
columns to each rank. The schema 2 locator in `state-archive.json` binds the
original graph to the reconstruction certificate and a nested `storage`
locator. Each rank retains its schema 1 files and checksums. Use
`result.iter_states(depth)` to read full original tuples, including after
the session closes. Exhaust the iterator to check the payload digest. Read
only through `result.archived_through_depth`. A disk quota may leave the
last computed layer outside that range. The coordinator reserves separate
space for original-width terminal samples while the rank writers run.

In the [two-GPU capacity comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/1888d6509d9aa106f7e7448984dc360a33a95d5f/docs/acceptance/2026-12-17-continued-resident-3060),
1,792 MiB of free VRAM per GPU allowed balanced to complete depth 21
(2,097,152 states). Maxmemory stored one independent column out of 68,
placed its hash index in host RAM and completed depth 24 (8,388,640
states). Only maxmemory completed this graph under that pressure.

With an existing healthy group and insufficient space for another cold
communicator, automatic local maxmemory can admit a larger compact Batch
queue and a hybrid hash index. The index uses available device memory
first. A smaller queue and a host index require fresh admission on a
capacity retry. An aborted communicator cannot be reused. Check
`execution_selection.resident_hash_plan` for both queue sizes and the
host budget. An admission decision alone provides no speed evidence.

When a peer already has room for only one parent's transitions, its queue
can stay at that floor if every rank reporting a memory stop can shrink.
The retry records `constrained_ranks` and `previous_queue_rows_by_rank`
in `capacity_recovery.workspace`. All ranks still undergo live admission.

For a segment budget stop, `segment_deficit_limits` records the shortfall
on each rank with usable allocation data. The retry can shrink rectangular
queues or compact producer batches beyond the usual halving when this
would cover the failed allocation. It accounts for the device reserve and
the remaining plan budget. For rectangular queues, if halving the shard
count still leaves too little space for one parent's labels per queue,
the planner can skip directly to a smaller power-of-two subdivision.
`segment_shard_limits` lists the ceilings from the measured deficits when
this changes the proposal. For example, starting from eight shards with
ceilings of four and three on two GPUs allows a two-shard proposal if
the owner layout permits it. No four-shard trial is needed. This estimate
does not apply to compact packets.

For compact packets with two producer tiles and three transmit and
three receive slots, the planner checks both pool allocations against
the reported wire record width, payload width, queue capacity and shard
headers. When they match, `carousel_bytes_per_row` in the deficit record
is the combined wire cost across the six slots. The retry caps both the
producer batch and the queue. No credit is taken for headers, decode
buffers or removing slots. If the pool sizes cannot be verified, only
the independently priced producer tiles can contribute.
These estimates describe one allocation only.
The runtime still checks every subsequent segment and preserves the best
committed prefix if none of the plans completes.

If live admission of a RAM index has already reduced all queues to the
proposed limits or below, the old proposal is redundant. A new segment
shortfall can replace that pending proposal in place. The replacement
uses the RAM index's observed sizes, requires fresh admission and appears
as `capacity_recovery.workspace.mapped_resize`. It adds no retry slots.

To inspect a superseded attempt, read `capacity_recovery.attempts[].workspace_by_rank`.
Each rank retains its queue sizes, available plan and producer fields, and
the allocation inputs for a matching segment budget stop. The reported
`segment_deficit_bytes` includes any device reserve shortfall. Missing
or stale inputs leave the deficit unspecified. This is the gap for the
failed segment, not a prediction of the remaining traversal size.

If the first run stops before reporting usable hash queue sizes, local
and cluster maxmemory can derive smaller queues from a later attempt.
An admitted RAM index can be paired with those queues even when its
original queues exhausted capacity. A rejected GPU-index plan with the
same queue dimensions does not exclude that combination. In this case
`capacity_recovery.workspace.resident_resize` reports `NOT_AVAILABLE`.
An equivalent configuration already admitted under another name can
supply the plan. A refusal alone cannot. The combined plan needs a
fresh memory check on every rank. Inspect `capacity_recovery.workspace.observed_on`
for the source attempt and `mapped_candidate` for the proposed combination.
Only the attempt history and selected result establish what ran.

For counts-only maxmemory, a hash series stop can trigger one
retry of the same mapped plan. The failing rank must have used at least
90% of its mapped index allowance. The new cap per rank is at most
double the original, 1 GiB, and one quarter of currently available host
memory divided among the GPUs. The smallest of those limits must give
at least 25% more room. External ranks sharing a node divide the node
allowance among themselves. All ranks use the smallest per-rank budget
across nodes. Missing host evidence disables expansion. Explicit index
limits also disable this adjustment.
The number of series allowed per lookup stays unchanged.

In the [two-GPU example](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/36b75d8/docs/acceptance/2026-12-22-mapped-series)
the first attempt stopped at depth 25. A restart completed all 44,000,006
states. Total native time was 217.89 seconds including the first attempt.
Use the zero-based `capacity_recovery.selected_attempt_index` on counts-only
runs to locate the retained result when a candidate name occurs twice.
The successful retry records `snapshot_retry_limit_bytes_per_rank`.
A subsequent counts request can reuse this plan only after the
current catalog and available RAM reproduce its identity and the runtime
readmits its geometry. Reuse carries no speed certification.
In a [same-session replay](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/c0426be/docs/acceptance/2026-12-22-snapshot-replay)
the second request ran one complete traversal with the larger index
allowance. The first call took 226.64 s and the repeat took 99.64 s.
The external allocation stayed fixed, but GPU baseline usage differed.

The one expansion can follow an earlier stop for a different reason.
In the [two external rank comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/eedf75b/docs/acceptance/2026-12-22-cluster-snapshot)
the first plan exhausted device segments and the second reached the
series limit. Increasing the mapped budget for the second plan allowed
a complete BFS on the third attempt. The next request readmitted that
plan and completed in one traversal. Both ranks ran on the same host.

With `save_all_states=True`, local and external multi-GPU maxmemory can rebuild an
append-only Batch hash index from the retained rank archives. It needs
the same graph, ownership intervals, native row representation and a
sealed archive covering every completed layer. The new plan can change
queue sizes and local shards. Each rank checks the source manifest,
index, payload digests and ownership, and imports each layer into a
private attempt. The ranks agree on counts before publishing a frontier.
Generation resumes from the last imported frontier. Archive output is
written again, so the disk budget must allow both generations.

`capacity_recovery.mode = ARCHIVE_CHECKPOINT` and
`archive_restored_through_depth` identify a selected restored attempt.
Its time includes import and cannot certify a fresh traversal rate.
External ranks read their own retained directories. All ranks must agree
on the original ownership intervals after live memory admission.
Counts-only runs, different ownership and rolling history still restart
from the seed. This recovery is scoped to a live
request and does not load arbitrary user-supplied archives.

In the [external rank comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/5f2ba6413119dcf225c093d2ec5a5ac7d8062d1c/docs/acceptance/2026-12-18-external-restore),
two workers on one host restored depth 18 and completed depth 20 after
the rank limit was raised. All 524291 archived states matched the oracle.
This test exercised import with explicitly configured plans.

In the [two-GPU import comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/6b74276e3b8b9c88af0f3b760dff56f796502a2b/docs/acceptance/2026-12-18-hash-restore),
both ranks restored depth 18 and completed the same 524,291-state
archive. Native time including export fell from 0.5995 to 0.5119 s
at the same peak VRAM. The fixture imposed a depth stop and selected
Batch explicitly. It did not test automatic recovery under VRAM pressure.

In an automatic local session on a warm multi-GPU group, a separate pilot
needs space for its own CUDA context and routing buffers. Both presets can
use an admitted direct plan of the requested preset on the current group
when a rank cannot cover the cold reserve. For a `maxmemory` export, the
selector can also skip isolated trials when the space above that reserve
is less than one warm reserve (capped at 256 MiB).
It first checks independent certified direct Push plans in order of their
largest per-rank fraction of warm headroom used by the three rounded planes.
See `execution_selection.resident_coordinate_plan` for the admitted domain
and bytes per rank. If none qualifies, `maxmemory` also evaluates hybrid
and mapped hash. `ISOLATED_ARCHIVE_LOW_HEADROOM` records the margin case.
This admission decision precedes the BFS. `balanced` still stops at a
resource limit without trying a second execution plan.
Native workspace and disk admission, prefix checks and archive verification
still apply. Admission alone leaves speed `UNVERIFIED`.

In the [warm export comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/8364bda73c12539b937656ee2fdc82f78365d1c1/docs/acceptance/2026-12-17-projected-archive-3060#full-state-export-at-the-same-memory-pressure),
the former request failed before traversal. The revised request returned
all 131,079 original matrices in 19 layers. Relative speed is unverified.

The capacity log treats a failure to grow the exact hash directory or
allocate its device view as a metadata capacity stop only when the native
report identifies the last committed depth. Maxmemory can then readmit
a smaller workspace. If the first run had no usable hash queue sizes,
the first retry with complete per-rank measurements can supply them.
The `workspace.observed_on` field in `capacity_recovery` identifies that
attempt. A shorter prefix can inform sizing without replacing the longer
result. The scheduler proposes at most one such resize under the original
deadline and checks live resources again. Only a direct resize of the
Registry plan inherits its worker settings. Cancellation and I/O errors
cannot trigger this retry.

The [warm two-GPU comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/3437ad210915836e611c0057e5a6fda64bb59b92/docs/acceptance/2026-12-17-projected-archive-3060#completing-a-graph-under-pressure)
reused the same device pair and pressure. With 32,768 queue entries
and the hybrid index, maxmemory completed the same graph in 0.552 s of
native traversal time, down from 6.801 s. Peak memory rose by 80 MiB on
the busiest GPU. The index stayed in VRAM during this traversal.

When a `maxmemory` window cannot reserve RAM or disk after proving the
shortest distance, its result retains that distance and the witness.
Window coverage starts only once a whole length has been written.

With local automatic `maxmemory`, a first verified reference can supply
the result directly. Look for `production_result_source="COMPLETED_LOCAL_PILOT"`.
The reason in `final_round_skipped` depends on the retained result.

* `CAPACITY_RESIDENT_REFERENCE_COMPLETE` requires the complete resident
  counts contract on every rank.
* For an isolated counts run, overhead covering the native BFS gives
  `CAPACITY_COUNTS_LAUNCH_DOMINATED`. An otherwise eligible completion
  with lower overhead gives `CAPACITY_COUNTS_SHORT_COMPLETE`.
* `CAPACITY_ARCHIVE_LAUNCH_DOMINATED` requires a complete verified archive
  and time outside native BFS at least as long as that traversal.

Pilot time includes the retained work. Relative speed remains unverified.
These earlier measurements illustrate the cost of redundant launches.

In a [warmed counts request on two RTX 3060 GPUs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/40a3f9e88cd7c151bedb83b6bc46b3dcd909a752/docs/acceptance/2026-12-17-counts-cost-3060),
the API call for 131,101 states took 17.88 s with 18 pilots and 2.15 s
with one. Physical peaks were unchanged. The retained native traversal took
18.37 ms compared with 15.51 ms previously and sent more data.

The [external-rank version on the same host](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/b87cfe493af95ab5820539071fae8dbee9d1456d/docs/acceptance/2026-12-17-external-counts-cost-3060)
used two processes. It took 24.36 s with 18 trials and 2.64 s with one.
For counts, only the coordinator publishes the merged terminal snapshots.
The selection records `production_result_source="COMPLETED_EXTERNAL_PILOT"`.
The two-rank measurement covers a single host.

For `balanced` counts, a complete local `current` trial or the first
external `balanced_default` trial can supply the result when time outside
the traversal covers the traversal itself. Full communicator reuse on
every local rank can also qualify. The report uses
`LOCAL_COUNTS_SETUP_DOMINATES` or `EXTERNAL_COUNTS_SETUP_DOMINATES`.
There is no fixed state count or one-second cutoff in this decision.
The coordinator checks the preset, original graph, layers, rank geometry
and requested output. A partial result or cached trial cannot use this
shortcut. Returning a complete result leaves relative speed unverified.

In an earlier [two-rank comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/81c42b919a69975f852bce6fd4919fc19ad2f0d3/docs/acceptance/2026-12-17-external-balanced-3060)
a 32,797-state counts query took 8.44 s with 11 full traversals and
1.76 s with one. The selected plans sent different amounts of data.

With `save_all_states=True`, each external rank holds its first complete
archive privately until selection. A subsequent trial releases it before
writing another archive. Each worker verifies its files and commits them
at its final location before acknowledging the common manifest. Rank zero
checks the per-layer totals and publishes the coordinator directory last.
Look for `production_result_source="COMPLETED_EXTERNAL_ARCHIVE_PILOT"`.
For automatic `maxmemory`, the first external reference can supply the
entire archive when the measured time outside traversal is at least the
native traversal time. This shortcut requires a complete, verified export.
It makes no claim about the relative speed of untried plans. If a pilot
fails to write a layer (`STATE_ARCHIVE_LAYER`), selection reports the
candidate and depth and stops. An explicit disk quota is a distinct
resource stop (`STATE_ARCHIVE_DISK_BUDGET`).

If every rank reports an archive quota, the selector can sum the usable
bytes after finalization reserves. When the computed rows alone exceed
that total even before index overhead, redistributing them cannot help
at this encoding width. `ARCHIVE_QUOTA_PREFIX` returns the first verified
partial export with status `INCOMPLETE` and records the bound in
`execution_selection.archive_quota_prefix`. It skips a repeat traversal
and stores no speed profile. A single full rank cannot establish this
bound. In [both local and external requests](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/3437ad210915836e611c0057e5a6fda64bb59b92/docs/acceptance/2026-12-17-projected-archive-3060#disk-quota-at-the-computed-frontier)
the driver verified 65,536 archived rows through depth 16 and confirmed
that computed depth 17 could not be read.

A [single-host balanced export](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/813744d4c1e7bfa72e24de112b43a4807a199f0f/docs/acceptance/2026-12-17-external-balanced-archive-3060)
took 22.43 s before and 2.62 s after publication changed. All 17 archived
sets matched. The returned native traversals each took about 56 ms.

In a [warmed two-GPU comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/51e281b3c48e02a4d7eaa129b35676e006649f79/docs/acceptance/2026-12-17-maxmemory-archive-cost-3060),
the API call for a 131,101-state archive took 60.71 s before this change
and 7.06 s after it. The native traversal itself took 0.115 and 0.123 s.
The faster call used 44 MiB more per GPU at peak.

For small permutation or modular matrix actions, the selector can give
the first screening round up to 64 layers within the existing deadline.
It can use the smallest admitted rank domain, separate symbol counts for
each group of positions connected by moves, or modular ranges with fixed
entries removed. For left matrix multiplication, each column is independent
of the other columns. The selector marks entries changed at the start and
propagates those marks to every row that reads them under any generator.
Unmarked entries stay fixed under all words. Groups that move together may have fewer reachable
combinations than this bound. It controls scheduling only. A completed result can be
retained after checking the requested output. On a [65,536-state example](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/e27582e8f1d2548db5a734c3b8ff14a439a58f75/docs/acceptance/2026-12-18-matrix-small)
both presets finished in one pilot. This reduces selection overhead without
establishing which untried plan would run fastest.

The decision to reuse a complete first archive uses the observed time
even when the graph exceeds the size limit for a deeper screening round.
For balanced, the first local reference or external trial zero can supply
the verified archive when the rest of the call takes at least as long as
the native traversal. A resident local reference can also qualify on
completion alone. For local maxmemory, a verified reference archive can
qualify when overhead covers the native traversal time. These decisions
leave relative speed unverified and do not extend a partial archive.
In a [two-GPU native comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/d9b470d/docs/acceptance/2026-12-22-archive-cutoff)
with 524,292 states, retaining the first verified archive reduced selection
from 17 attempts to one. API time fell from 42.17 s to 1.04 s while the
native BFS took about 0.34 s in both versions.

A confirmed pilot memory refusal can also trigger a fresh choice, recorded
in `execution_selection.pilot_capacity_replan`. In `capacity_recovery`,
`pilot_stop` identifies the original pilot and its confirmed depth when
available. Mode `PILOT_REPLAN` means the job made a single production
attempt. The `attempts` array excludes pilot time in both modes.
A failed native load, a timeout or a failed output write never authorizes a change of plan.
If live admission rejects the measured owner map or batch size, the ranks
report the rejection together. A geometry mismatch alone never authorizes a retry.

When production runs out of memory before committing even the start vertex,
automatic `maxmemory` records a `PRE_SEED` refusal without a depth or state
count. A retry requires a typed memory refusal before worker launch or
confirmation that the previous workers have stopped. External jobs require
agreement across all ranks. If no plan starts, the original admission
exception exposes `capacity_attempts`. Archive retries check current output
quotas. External archive publication also verifies every rank index and a
single matching seed across the ranks. Explicit plans and `balanced`
propagate the refusal immediately.
For count queries a fatal error in a later attempt still propagates.
Inspect `capacity_attempts` on that error and `capacity_best_prefix`
for the last accepted generation, or `None` before any committed layer.
The latter carries the layer counts even when the caller used temporary files.
When preflight excludes the requested reference, `NativeSelectionError`
includes the admission status and native code if available. Inspect
`error.selection["excluded"]` for the reasons for each excluded plan.
In the [two-rank experiment](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/6c1a5a904191acf9d07d3c956e6061cf97c7e0ac/docs/acceptance/2026-12-17-cluster-preseed-3060),
both counts and archive jobs completed all 12 layers after the holder
released memory. This establishes recovery under transient pressure.
The [transient pressure experiment](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/51e281b3c48e02a4d7eaa129b35676e006649f79/docs/acceptance/2026-12-17-preseed-3060)
shows how to distinguish an admission refusal from a committed prefix.

Each traversal retry starts at the original seed and shares the remaining production
time. The engine keeps the deepest verified output until a replacement
agrees on every shared layer size. See `result.report["capacity_recovery"]`
for the storage stops, depths and native seconds of the attempts. The
reported `bfs_seconds` belongs to the retained traversal. Within
`capacity_recovery`, `native_attempts_seconds` sums all production BFS
attempts including discarded work. It excludes pilots and refusals before
the seed. `new_states_per_native_second` counts the retained layers once,
excluding the seed, divided by this sum. Missing timing makes both fields
null. A zero total leaves the rate null. Measure the API
call for total elapsed time including discarded work. A successful retry
does not establish a speed ratio against an incomplete traversal.

For a Batch hash traversal the planner can reduce shards, batch and queue
sizes, move the exact index to mapped host RAM, or combine both changes.
A full-history device hash retry must fit the already verified prefix.
The local and cluster planners sum optimistic whole-row capacities from
the fresh rank plans and live free memory. If even perfect distribution
cannot fit that prefix, the attempt records `RESIDENT_PREFIX_EXCEEDS_CAPACITY`.
For modular matrix actions the planner can also certify a lower bound
on the ball through the next depth. It checks for a projected coordinate
where a subset of the generators appends all digits in a common radix,
with offsets invariant under that subset and in arithmetic progression.
The planner also recognizes the opposite digit order. For instance, the
moves `(x, y) -> (x + d*y, b*y)` for digits d from 0 through b-1 add
the least significant digit first. The compiler verifies the scaling
identity for every action in the subset. If the stride shares a factor
with the modulus, the bound saturates at the shorter residue period.
Additional actions may reach more states. If that bound exceeds both the retained
count and the optimistic device capacity, the retry records
`RESIDENT_NEXT_BALL_EXCEEDS_CAPACITY`. This bound never advances the
committed depth or replaces a traversal. Rolling history,
offloaded history and packed affine keys have separate storage contracts.
After a device allocation or segment budget stop it can also pair a certified
packed affine key with a mapped index. Each retry needs a fresh admission
on every rank. Profile reuse requires evidence for the exact key codec and
actual host index installations. A mapped scratch buffer alone is insufficient.

On a supported Compact Batch hash capacity stop, owners finish outstanding
reads and return receive credits. The ranks discard the unfinished layer
together. `packet_capacity_drained` marks a rank that handled the stop
without aborting its communicator. A retry still starts at the seed
with fresh admission.

Within one append-only traversal, a growing mapped hash index can keep
whole immutable sorted runs and rebuild only the suffix. The old views
stay live until the new index is ready. `hash_snapshot_reused_prefix_rebuilds`
and `hash_snapshot_reused_prefix_rows` count this work within the attempt.
No visited history carries over to a retry.

A warm group can sometimes run with less free memory than a fresh
communicator needs. If a pilot reports a headroom refusal and all ranks
still have a usable warm group, automatic `maxmemory` can admit the
combined packed key and host index before starting production. See
`execution_selection.pilot_capacity_replan.warm_placement` for the reserve
and shortfall by rank. This does not lower the cold reserve. The [fixed
pressure comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/a5d6e245383da4933f47cae46d29a43c66edf718/docs/acceptance/2026-12-17-packed-product-3060)
reached depth 27 instead of 20 with this placement. Only the independently
certified product plan completed that input.

For cluster layer counts, rank zero publishes a recovered result only
after every worker has installed its local result and acknowledged the
current attempt token. On Linux the coordinator exchanges the old and new
directories atomically on the output filesystem. A missing or stale
acknowledgement leaves the previous public prefix in place. If the
connection fails during commit, inspect the coordinator's output before
removing any sibling `mgbfs-capacity-*` directories. They may hold the
other generation on a worker. The exchange is atomic per filesystem.
It does not make independent hosts crash-atomic as a group.

For automatic layer counts, a session can remember the recipe that finished
after a memory stop. On the next identical request it checks the current
catalog, memory and native launch geometry before running a new BFS.
Look for `cache_decision.reason="RECOVERY_RECIPE_READMITTED"` and
`production_recovery_confirmed=true` under `execution_selection`.
A hit runs no new pilots. The earlier completion supplies a layer-by-layer
check. Its speed remains `UNVERIFIED`. Archive requests and Registry
overrides keep their own admission rules.

This recovery applies to automatic native portfolios with supported
placements. Explicit configurations, user cancellation, exhausted time,
loss of a rank and archive I/O errors do not request another BFS. Distributed
state archives keep a verified generation on each rank during a retry.
A second generation needs space for both the retained prefix and new output,
plus any concurrent history files. Each rank checks its live free space.
An explicit archive cap includes both generations. For external ranks the
planner divides the shared free space among writers, returning any unused
share of a capped writer to the others within their own limits. Local
launches use the minimum common allowance. If the new generation cannot
store even the certified number of state rows through the next depth, the
planner skips that retry. Passing this lower bound does not guarantee
enough space for the actual owner distribution or layer indices.
The coordinator publishes
the replacement only after the ranks agree on it. When the disk quota
stops a retry during a layer, the engine retains that generation only if
it has more fully archived layers than the previous one. The recovery
report separates `completed_depth` (counts) from
`archive_completed_through_depth` (readable states) on each attempt.
A disk stop ends recovery. Read the returned manifest
for the final worker paths. A storage stop in a reduced pilot alone cannot
exclude an admitted full-sized retry.
If no alternative finishes, inspect `result.completed_depth` and the attempt
records. A series limit is an index constraint, distinct from exhausted VRAM.
After a series limit, recovery prioritizes a different exact lookup strategy
over relocating the same index. A segment or descriptor allocation failure
can also trigger recovery. A change in storage never relaxes key equality.

For matrix actions, each generator left-multiplies every column by the
same matrix. Native `nearest` and `window` keep one copy of equal starting
columns when all targets have the same equalities. This works even with
signed wrapping and distinct moduli. For a common prime modulus with
canonical inputs, the planner also looks for independent start columns
`J` and coefficients `C` such that `X = X[:, J] C`. This equality must hold
exactly for the start and every target. It is preserved by each left
multiplication when signed arithmetic is safe modulo the prime. The planner
checks the dot product bound for odd primes. For 2, wrapping preserves parity.
A fixed work limit keeps the choice consistent across ranks. Without a
certificate the search retains the original columns.
For a common composite modulus the planner can also certify column
relations using invertible row operations. Each pivot must be coprime
to the modulus. A nonzero remainder with no such pivot rules out this
reduction. The same rule works for signed wrapping (`mod=0`) by computing
modulo 2^64 and restoring signed values. With other moduli, wrapping is
safe when the modulus divides 2^64 or the dot product cannot overflow.
When every generator fixes a starting column, induction on the word
length proves that it stays constant. Native path searches and automatic
`maxmemory` traversals can omit these columns if at least one column
changes and this saves space over the other certified column layouts.
The start must be canonical for each nonzero modulus.
For example, left multiplication by the shear `[[1,1],[0,1]]` modulo 5
from the identity retains just the second column. The first column stays
`[1,0]`. A path query must match every omitted value in every target.
The `matrix_fixed_columns` decoder restores those values for each archived
row. It stores each distinct fixed column once in the coordinate proof.
The `matrix_fixed_basis` decoder first inserts any constant columns of
the selected linear basis, then reconstructs the original matrix.

Even when every column changes, the compiler can detect a fixed offset.
For the same shear, start with columns `[0,1]` and `[1,1]`. Both advance
by `[1,0]` at each step. Storing the first column suffices because the
second is always the first plus `[1,0]` modulo 5.

For a common safe arithmetic domain, stack all initial differences
`D_g = G X - X` vertically into D. The compiler checks `D = D[:, J] C`
exactly and computes `K = X - X[:, J] C`. Thus `G K = K` for each label,
so after any word W the decoder recovers `W X = (W X[:, J]) C + K`.
The `matrix_affine_columns` plan uses this identity only when it saves
additional columns and reconstructs every requested target exactly.
If every entry of D shares a divisor g with the modulus q, the compiler
searches for coefficients using D/g modulo q/g. It checks the resulting
identity on D modulo q. Stored states and transitions retain the original
arithmetic, including signed wrapping for q = 2^64.
Over composite moduli the search uses invertible pivots and can miss
valid reductions. A partial factorization cannot authorize compression.
Existing archives use the decoder selected when they were written.
`native_path_coordinates` records both graph digests and the reconstruction
data for the selected layout.
The public start, targets, generator IDs, path words and witness check
retain the submitted coordinates.

For automatic multi-GPU `nearest` and `window`, `maxmemory` considers the
cost of restarting the exchange. A memory stop can retire a working NCCL
communicator. If every rank has a warm communicator but any rank lacks
the cold reserve, the planner can request a bounded host-mapped Batch
hash index before the first search. The host RAM budget is shared across
ranks on the same node and both sides of a bidirectional search. The
native plan must still fit on each GPU. `PRESELECT_MAPPED_INDEX` records
the initial placement. The first attempt retains ordinary packet queues
when the estimated packet buffers fit in a quarter of the smallest warm
headroom. Above that threshold, it bounds the queue before launch since
a resource stop can make a cold restart impossible. This estimate guides
batching. Every rank must still pass live memory admission.
Explicit index and queue limits take precedence.

Automatic `nearest` and `window` can return `UNREACHABLE` before traversal
when every target violates a certified invariant. See `domain_exclusion`
in the report. Permutations preserve the multiset of labels in each
position component. Where the labels are distinct, the component signs
must also form a vector in the binary span of the generator signs.
For example, a move that always swaps two blocks internally at once
cannot by itself change the parity of just one block. Within a bounded
work budget the selector also applies each generator to ordered pairs
of positions. Each orbit of pairs preserves its joint histogram of
labels, including repeated labels. This can rule out a change in just
one synchronized block even when both signs agree. Matrix actions
can exclude targets outside a certified affine or residue domain.
Membership alone does not prove reachability. If any target survives,
the search still considers the original targets.

For native `nearest` and `window`, synchronized position components
can share a single representative when every labeled generator acts
identically under a fixed position map and the seed determines the
copied symbols. The same map commutes with inverse moves. The coordinator
reconstructs every submitted target before accepting the projection.
One mismatch disables projection for the whole request. Target indices,
duplicate move IDs and loops retain their original meaning.
`native_path_coordinates.kind = synchronized_permutation` records this
choice. If `maxmemory` also encodes the remaining symbols into byte
planes, `storage_coordinates` describes that inner encoding.

For automatic `nearest` queries on permutations, the selector tracks one
occurrence through the directed position graph, retaining the original
move IDs. Every solution must move it to some matching position. For a
repeated symbol, every copy at every compatible target is eligible.
If a shortest projected word also reaches the
entire corresponding target, it attains the lower bound over all targets.
The result reports `analytic_marker_path`, `marker_start_position` and
`marker_end_position`.
This is a host-side certificate. It gives no GPU traversal rate.

The selector tries up to 16 single positions. If a projected word misses
the full target, the selector can trace a mismatched position backwards
through the word and track that source occurrence alongside the first.
Each refinement excludes that failed assignment while preserving every
valid solution. The joint search keeps at most eight positions and inserts
at most 8,192 new tuples across refinements. Both stages share a 100 ms
planning allowance inside the query deadline. The lists
`marker_start_positions` and `marker_end_positions` describe the complete
projection. Failure to lift a word proves no impossibility.
For `window`, the selector can also build a bounded table of possible
suffixes indexed by the tracked positions and the exact remaining length.
`analytic_marker_window` keeps distinct generator IDs, including loops,
and checks the full input before writing. For small windows it replays
each candidate. When replay would exceed the work limit, the selector
can share continuations at equal full states, tracked positions and
remaining lengths. Each labelled edge is retained. In this case
`exact_window_word_count` counts all valid words even if an output limit
stops the writer. It does not certify that the words were written.
`projected_word_count` counts candidates before this final check.
Only a successful flush advances `completed_through_length`.

If the table exceeds the time or space limit, ordinary search remains
eligible. Automatic `maxmemory` can reuse the proof for distance alone.
In that case `distance_backend` identifies the proof and native CSR
processes every original label. Explicit native requests retain both
native phases.

For permutation paths wider than 24 positions, `maxmemory` can number the
symbols in the start and ordered targets and split each number into bytes.
Each original move permutes every byte plane identically. The native search
compares all bytes and keeps original labels, including loops and duplicate
moves. See `native_path_coordinates` for the inverse mapping. The compiler
also accounts for reverse roots in bidirectional queries. A forward search
with an already byte-sized start needs no extra planes.

When a warm session has too little headroom for a cold restart and the
automatic packet is too large, `maxmemory` can reduce the queue before
the first attempt. If the host index is unavailable, look for
`PRESELECT_QUEUE_ONLY` and `mapped_index_blocked` in the capacity report.
The index stays on the GPU. The requested cap is an upper bound, so the
actual allocation can be smaller for a short frontier.

After a confirmed `CUDA_MEMORY` stop, `maxmemory` can retry a segmented
Batch phase once from the original seed. If the host index cannot be
admitted on every rank, `replay_plan=QUEUE_ONLY` keeps or moves the
index onto the GPUs and tightens the automatic queue limit where possible.
A single rank losing host RAM can trigger this collective change. At the
one-parent minimum only a change of placement justifies another attempt. The ranks still check the remaining time,
live device memory and any required space for retained CSR data. The new plan can tighten the
packet cap even if the index was already mapped. The initial automatic cap
is at least 2,048 rows. A retry can go lower but must still hold every
original label of one parent. When a retry first moves the index to host
memory, a verified 512-row queue can shrink to 256 rows even if the new
admission allows larger batches. At the one-parent minimum, the retry
retains that limit and can change index placement. If a running search
already used a mapped index, a fresh collective RAM vote can also permit
one retry at that same minimum when the per-arena allowance at least doubles
(`GROW_MAPPED_INDEX`). This threshold limits retries caused by RAM jitter.
During packet reduction the same rule applies to the largest allowance
already tried. The next attempt can combine a smaller packet with a larger
index or keep the minimum packet and grow the index alone. The preceding
attempt records `next_index_reason=RAM_BUDGET_GREW`. The four-retry limit
still applies. The allowance does not measure actual usage.
For a launched job the workers must agree on
the prior admitted bound. For a refusal before any worker launches, only
the requested limit is known. A [two-GPU nearest request](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/49440036a27691c53fc2fa9d83c1465a391d8757/docs/acceptance/2026-12-17-resident-csr-and-path-3060#nearest-after-a-pre-seed-memory-refusal)
completed with a 1,024-row limit after the initial 2,048-row request saw
a transient memory refusal.
The report preserves the original attempt and identifies the selected one.
If the new plan fails RAM or disk admission before launching, the prior
committed result remains available.
It keeps the original generator IDs and direction, asks for a bounded
host-mapped hash index and passes a fresh admission check on every rank.
A typed memory refusal at admission can prompt a fresh plan before any
workers start (`REPLAN_BEFORE_SEED`). The same mode also covers a
segmented run that launched but failed to allocate its first arena.
Every rank must independently report the same route or lane memory
refusal and exit before any result or CSR was committed. A forwarded
error from one rank is insufficient. Check `native_path_admission.launched`
and `retired_ranks` in the first attempt. The new attempt uses a separate
`mapped-index` or `queue-only` directory. If the intended retry directory
exists but is empty on any rank, all ranks can agree on a new sibling
with the `-fresh` suffix. This also applies to `packet-reduced`, `packet-floor`,
`packet-mapped-floor` and `packet-device-floor`. A nonempty directory, a link, an inaccessible location
or no common free name blocks that retry with
`PATH_CAPACITY_UNRETIRED_OUTPUT`. Existing files stay untouched.
When reading window output, the engine follows `replay_directory` for
the first retry and `selected_directory` for later retries.

A worker result with explicit null coverage
can also qualify. These cases preserve an unconfirmed depth zero.
If all retry workers retire before the seed with a confirmed memory
refusal and their admitted queue exceeded one parent, automatic selection
can try a smaller queue. It halves the admitted limit once if the result
still fits at least 32 complete sets of generator labels. A further attempt
can reduce the queue to one parent's labels, either directly or after
another unanimous retirement. Each attempt uses its own directory.
When a change of placement or packet size is possible, the ranks refresh
available RAM and agree on the remaining time. Ranks sharing a node
share its budget. Bidirectional searches divide each rank's allowance
between two arenas. This step can lower the per-arena request but
cannot raise it. If a rank cannot confirm available RAM or the shared
allowance is zero, the engine requests a device index with the smaller
packet and checks VRAM again. At minimum packet size the engine can
still change placement once if the other index has not already been
tried at that limit. The total is bounded by four retries after the
initial attempt. The best committed result remains readable during recovery.

If the device plan was chosen because RAM was unverified or insufficient,
the ranks can admit a mapped index when all nodes report enough RAM.
Missing runtime support still excludes it. The history keeps the first
retry's placement in `replay_plan` when it was queue-only. Inspect the
individual attempts for later placement changes.

The preceding attempt records the change in `next_index_reason`.
`RAM_BUDGET_RECOVERED` indicates a new mapped budget. In the
[two-rank recovery example](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/586e454/docs/acceptance/2026-12-22-window-ram-return)
both versions finished at length 22. The new plan requested 512 MiB per
arena on its third launch. This demonstrates placement recovery only.
`RAM_BUDGET_REDUCED` indicates a smaller mapped request.
`NO_VERIFIED_RAM_BUDGET` indicates a switch to the device index.
See the [two-rank window example](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/8a662ed/docs/acceptance/2026-12-22-window-refresh)
for the latter case. An explicit
queue limit disables this step. A failed admission has no committed layer
and cannot replace the earlier result. All attempts share the work deadline.
The same packet schedule applies after a retry runs out of GPU memory
during search.
The deepest confirmed prefix survives a shorter or refused final attempt.
For a window, the same retry first charges each rank for all retained CSR
generations and refreshes free disk space. It reserves half the free space
and skips the restart if the remaining quota cannot hold the selected prefix.
Leftover spill files count against available space. When a rank reports
valid committed bytes, only those bytes set its estimated minimum for
rebuilding the prefix. The new writer still enforces its entire quota.
Under a deadline, a prefix already covering the first requested length
takes priority for output. Enumeration reads a single selected generation.
In a [two-rank test on one host](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/40aca9b/docs/acceptance/2026-12-20-path-floor),
both nearest and window completed after two transient allocation failures.
The intermediate queue reduced nearest API time from 40.24 to 5.52 seconds.
Window returned all 12 labelled words with similar times for both queue sizes.
See `result.report["path_capacity_recovery"]` for the recorded attempts,
the retained attempt and any reason a restart was blocked. Requested host
bytes are an upper bound. They do not measure actual RAM use.

If a retry is cancelled or times out, the request's `stop_reason` reports
`CANCELLED` or `TIME_LIMIT`. The selected attempt can still be an earlier
one with a longer confirmed prefix. Its own `stop_reason` remains in
`attempts[selected_attempt]` for that phase. For a window, only
`completed_through_length` describes complete word export.

Within each reported `nearest` or `window` recovery, rank zero records
`phase_wall_seconds` per attempt, including admission and collective waits.
A timed refusal can have positive elapsed time even if no GPU kernel ran.
An attempt skipped before its phase call has a null duration.
`phase_wall_seconds_total` sums the measured attempts.
`unselected_phase_wall_seconds` excludes the retained attempt, even when
the first attempt retained the best prefix. These totals exclude replanning
between attempts and final word export. Use `elapsed_seconds` for the whole request.

In a [two-rank external nearest search](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/8832bc4d28e01cbce24d90266a099d0d494489ac/docs/acceptance/2026-12-17-segmented-path-retirement-3060)
on one dual RTX 3060 host, both ranks reported
`SEGMENTED_BATCH_ROUTE_ADMISSION` before checking the seed. Once the
temporary VRAM load ended, the new group completed the search. Both
attempts together took 4.20 s. The returned word used generator ID 1
eighteen times and matched the exact minimum. This verifies recovery
after a transient refusal. The experiment left sustained pressure and
relative search speed unmeasured.

In a [two-rank nearest search on RTX 3060](https://github.com/TryDotAtwo/MultiGPUBFS-archive/blob/3a569803745532880cc8e9db7080a7bc31272aa0/docs/acceptance/2026-12-17-public-bfs-3060/README.md#forward-nearest-under-memory-pressure)
with 1,088 MiB of free VRAM targeted per rank, the earlier plan reached
depth 24. Initial host index selection found the verified 25-step word.
These runs establish a capacity difference for this task. They do not
measure relative speed on a completed search.

A window retry keeps the first CSR intact and charges both generations
against the disk budget. Each owner counts the retained file lengths, including
leftover spill, after the first worker finishes. Missing or inconsistent storage
evidence keeps the original peak reservation. Only one generation supplies the output writer.
With a finite deadline, a forward window can retry while its committed
depth is below the proven `d_min`. Once the first generation can emit
a requested length, the writer keeps the remaining time. Read `d_min`,
`window_graph_completed_through_length` and `completed_through_length`
separately to distinguish the shortest distance, available graph and
committed words. In `maxmemory`, finishing a nonempty length closes its
Parquet part before the writer begins a longer length. A later disk error
can leave an incomplete search with valid shorter words. Use
`completed_through_length` to determine which lengths are fully committed.
See the [injected disk-full example](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/51e281b3c48e02a4d7eaa129b35676e006649f79/docs/acceptance/2026-12-17-window-enospc-3060)
for a graph ready through length 19 with output committed through length 18.

Use `compare_preset_runs(balanced, maxmemory)` for paired results on
the same host, GPU order, graph, start, limits and output contract. It
can confirm a completed capacity retry against an interrupted control with a
matching committed prefix. Only two complete traversals with compatible
measurements can establish a full-run slowdown. It never sums asynchronous
per-device maxima into a simultaneous peak. `UNVERIFIED` means the pair
cannot support that performance comparison.

When comparing complete traversal plans, `maxmemory` allows up to 10× the balanced time if the measured peak device-wide VRAM is at most half on the same workload, hardware and pressure. The ordinary comparison limit is 4×. For comparable segmented pilots the automatic policy retains the balanced control unless another eligible plan lowers the observed peak. Estimated segment rows alone cannot establish a memory gain. Bounded hash uses device memory for its index by default. A measured `maxmemory` plan can use a bounded pinned host pool for the index. The receipt reports the configured cap and the observed allocation separately.

When a session reuses a plan, `execution_selection.seconds` and `attempts` describe the original selection. The session reports `execution_comparison_scope=ORIGINAL_PILOT_ONLY` and `execution_selection.pilot_selection_seconds_this_call=0`. The API still spends time on live admission and execution. A change in memory pressure invalidates the earlier archive timing even when the new archive is complete.

`balanced_reference_scope=MATCHED_PILOT_COHORT` applies the limit to comparable plans in the current selection. The capacity portfolio can also check an eligible compact recipe shared with `balanced`. `public_balanced_slowdown_status=UNVERIFIED` means this evidence does not establish a slowdown ratio against an independently selected public `balanced` run.

`tune="auto"` can consider disk-backed exact history for directed traversals when each rank has suitable Linux scratch space and the native runtime supports it. The planner shares the available RAM and disk budget among ranks on each node. A measured speed or memory comparison requires a full traversal that actually wrote history to disk. If resident plans hit memory limits, selection can use the disk for more coverage and report the speed as `UNVERIFIED`. With `save_all_states=True` and the rank-budget archive capability on every worker, the history index uses the archive's filesystem. The planner reserves the format minimums and divides the remaining disk share by the encoded row sizes, accounting for temporary history compaction. The same limits apply during the pilot and the main traversal. Automatic per-rank disk quotas round down by less than 1/256 of the observed share so small free-space changes can reuse a confirmed session profile. On a local cache hit, compatible GPU buffers remain available to the next launch.

For layer counts, the same selector can use `/dev/shm` when all ranks share a verified Linux tmpfs mount and cgroup. This applies to both local and single-node cluster sessions. The planner budgets file pages and index scratch from the same available RAM. Each launch gets private rank scratch directories.

After a verified `PRE_SEED` memory refusal or a confirmed storage stop,
local `maxmemory` with `save_all_states=True` can retry with exact history
in `/dev/shm` and the state archive on a separate local disk. If another
attempt first commits a prefix and runs out of memory, the pending RAM
option stays available with the retained archive charged against the quota.
This requires a verified
zero-swap cgroup and a disk filesystem identifiable by the native writer.
Overlay mounts and external ranks are ineligible. The disk quota still
includes the previous archive. For a selected `hash_tmpfs_history` retry,
each rank records the archive device, filesystem and quota in
`exact_cold_history.split_archive`. Check `rows` in `exact_cold_history`
to see how many states actually moved to tmpfs.

To configure disk history directly, set `MGBFS_SEGMENT_HISTORY_DIRECTORY` to an existing absolute scratch directory and set `MGBFS_SEGMENT_HISTORY_RAM_BYTES` and `MGBFS_SEGMENT_HISTORY_DISK_BYTES` per rank. Each rank keeps three GPU layer banks and moves older exact states to its own disk index. The disk budget includes sorting and compaction files. The RAM limit covers the index and its working buffers. The OS manages the filesystem cache separately. This mode uses Batch with exact exchange. Cluster workers that advertise `segmented_exact_cold_history_rank_budget_v1` can use different scratch directories and limits on each rank. For a native state archive, `MGBFS_STATE_ARCHIVE_DISK_BYTES` optionally limits each rank's payload, index and finalization reserve. The automatic SSD plan reserves the sum of the explicit archive quotas on each node and shares the remaining disk budget among that node's history indexes if their minimums fit. Set the quota on all cluster workers when using it. If the limit prevents writing a layer, the archive retains its previous complete layer. The report gives the computed BFS prefix and the archived prefix separately.

Automatic traversal can count exact layers on the coordinator for certified XOR distances, independent adjacent-swap paths, Cartesian products of permutation components, or independent translation directions in coupled rotations. A component with distinct symbols and an exchange for every pair of positions uses the cycle count for exact distance. The rotation certificate can use unequal effective periods. The planner derives these cases from the actions and starting state. For a bounded set of XOR relations, it groups coordinates flipped by the same moves and counts states by their Hamming weights in those groups. With `save_all_states=True`, it streams the same layer archive. If the certificate or bounded computation is unavailable, selection proceeds to eligible GPU plans. Analytical `window` streams words with their original generator IDs for certified XOR and permutation actions.

The solver can also prove independent factors in coupled affine coordinates,
including rotations and reflections whose full local action tables have been
verified. For `analytic_affine_hamming`, translations must cover all nonzero
steps on each independent axis. Every other action must change at most one
of those coordinates everywhere in the certified space. Distance then equals
the number of nonzero coordinates relative to the start. This shortcut
supports counts and state export. Labelled searches keep the original actions,
including conditional moves that fix the start.

An analytical state archive has one rank on the coordinator. Its payload, index and finalization reserve also count toward `MGBFS_STATE_ARCHIVE_DISK_BYTES`. If the next layer exceeds the quota, the result reports `INCOMPLETE` with the fully written prefix.

For modular matrix actions, automatic traversal can return
`analytic_matrix_radix`. The selector tries to reconstruct the state from
the integer represented by a generator word. It checks periodicity, an
injective projection within the period and every labelled transition
using finite differences of degree at most eight. A successful proof gives
the shortest length from the least nonnegative representative. This is a
CPU calculation. With `save_all_states=True` the coordinator reconstructs
the original vectors in bounded blocks. Use elapsed API time for this
output. The reported zero native BFS time cannot be used for GPU throughput.

The selector can also identify a periodic group of rows that advances
identically under every label. It checks that the group repeats a tuple
within 256 steps and that the other rows never read a
changing phase row. If the remaining action has a certified radix decoder,
`analytic_matrix_phased_radix` keeps each phase as a distinct state.
For transient length t, period p, radix b and base domain D, the new
representatives at depth d start at zero for d < t+p and at b^(d-p)
otherwise, ending before min(D, b^d). A transient phase occurs at only
one length. Its contribution is limited to the representatives available
at that length, even if the base domain is larger.
Leading zero digits allow padding to the requested phase. Only the previous
visit to that phase can exclude representatives from this interval.
Archives restore the original rows. Route queries enforce the target phase
at the final length and preserve distinct generator IDs for repeated actions.

Some labels can leave both the clock and every reachable state unchanged.
The selector first tests the remaining actions for a certified phased
radix representation. A matrix congruent to the identity is idle after
the signed arithmetic checks. For other seed-preserving matrices G, the
selector checks (G-I)X on each nonempty layer of the reduced graph.
For fixed phase the restored coordinates X are Newton polynomials of
degree at most k. Checking the first k+1 consecutive representatives
(or all if shorter) proves equality on the interval by finite differences,
including over composite moduli. Since the omitted actions then fix
every reachable vertex, reinserting them cannot enlarge the orbit.

Archive layers and distances use active steps only. For a window, every
active word of an admissible length is expanded over all placements of
the original idle labels. A transient phase can therefore occur at more
than one output length. Deleting exactly those labels recovers a unique
active word and its positions. Distinct labels with equal actions remain
distinct. If the proof fails, this reduction is unavailable.
In a [two-GPU archive comparison](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/6e3207f/docs/acceptance/2026-12-22-orbit-clock)
both versions matched all 524292 states. Automatic recognition reduced
API time from 49.29 s to 0.621 s, primarily by avoiding pilot work.

Within the radix compiler's input and time budgets, it can also recover a hidden
phase by subtracting a linear combination of other rows. For a row z that
no other row reads, write its action as z' = a z + r X and the remaining
action as X' = A X. The compiler seeks h = z - t X such that
h' = a h + (r - t(A - aI)) X depends only on h and fixed rows, with
the same offset for every generator. It intersects the constraints using invertible
two-column transformations and retains all solutions to each intermediate
congruence, including when the coefficients have common factors with the
modulus. It checks one resulting transform against every equation. Other
transforms may exist if that choice exceeds the bounds. Intermediate integer bounds, the phase
cycle and the radix decoder still need separate certificates. Route
targets use the forward transform and archives undo it column by column.

A session keeps one certified matrix radix decoder for reuse by BFS,
nearest and window, including requests on a cluster coordinator. The
ordered action and seed must match. The decoder stores no query targets,
output files or timing decisions. Each request still checks its own
limits. Closing the session releases the decoder.

When several rows read the phase, the compiler also tries a common
direction v satisfying G v = a v for every generator G. It searches
a bounded set of multipliers (including 0, 1, -1 and diagonal entries)
and normalizes one entry v[z] to 1. Subtracting v[i] times row z from
every other row then isolates column z. This change is reversible even
for a composite modulus. The transformed actions must still pass the
integer bounds, phase and radix proofs above. The compiler can miss
other directions. A failed search gives no evidence of unreachability.

For example, suppose the stored rows are (x+z, y, z, 1), with
y = x² and z = x + (depth mod 2) modulo q. The direction (1,0,1,0)
lets the compiler recover x before separating z-x. When the two moves
give x' = 2x and x' = 2x+5, starting at zero modulo 15,900,003, the two
phases together cover 31,800,006 states in 26 layers. Counts follow
from the intervals above. Export still enumerates each original state,
and route queries apply the inverse sequence of coordinate changes.

The decoder also accepts actions proved to leave every state unchanged
or to set the accumulator to a single digit. Neither can shorten a path.
An identity can be deleted and a prefix ending in a reset can be replaced
by the corresponding digit from the start.

For `nearest` and `window`, the solver checks every decoded target
coordinate. It groups words by their last reset, including a separate
group without resets. Before the last reset every label is possible.
After it, a suffix with k appended digits in base b and initial digit a
must encode the target residue minus a times b to the power k, modulo
the period. The solver enumerates those codes with leading zeros,
inserts identity labels at every admissible position and expands
identical actions back to their original generator IDs. The Parquet
writer confirms a length only after all its words have been flushed.

A second CPU decoder, `analytic_matrix_scaled_digits`, handles disjoint
layers that accumulate digits from least to most significant. For example,
start at (0, 1) and use (x, y) -> (x + d y, 2 y) modulo 8 for d in {0, 1}.
The four layers contain 1, 2, 4 and 8 states. Their second coordinates are
1, 2, 4 and 0. Every action fixes all eight terminal states.

The selector looks for a common direction h with an invertible coordinate
and proves every action fixes h. For each depth it checks that all actions
either act as identities throughout the orbit or map the layer origin to
the next line with a known offset. Linearity gives the exact transition
for every index on the line. The compiler shifts and merges intervals
modulo q, preserving gaps and counting overlaps once. This also handles
redundant digits such as 0, 1 and 3 for base 2. It rejects intersecting
lines, excessive fragmentation and unconfirmed termination.

Archiving generates each state in bounded blocks. Window enumeration
uses the original labelled shifts and checks membership in the preceding
layer. Identity labels can occur between moves, and every label is a
valid suffix once the terminal layer is reached.

On a supported compact direct-rank backend, the selector can compare adaptive sender deduplication with the same rank plan. Each rank samples two tiles of real work and changes its policy after committing a layer. The receipt reports whether filtering activated, its first committed source depth, and the number of omitted remote rows.

With compact hash or supported direct-ranked Dense Push, measured generation imbalance can trigger bounded parent transfers between disjoint rank pairs at a layer boundary. The exact visited owners stay fixed. Each rank can stage at most one transfer per layer, and the model charges link delay to both participants. For Dense, the helper receives 64-bit local IDs and expands them in the donor's coordinates. The Dense runtime supports this path with fixed ownership, sender filtering off, and no full state archive. Receipts expose `generation_max_pairs_per_layer` and count parent payload bytes separately from child packets.

The transfer estimate separates startup from time per row. A small first
send can raise the startup estimate. Two sufficiently different completed
sends on the same directed link can identify the incremental cost per row.
The planner uses only earlier committed observations. When available,
`generation_samples_by_rank` records the first 65 source layers, including
loads before transfer, the quoted cost and the actual transfer duration.
For longer traversals use the cumulative counters for the full run.
If a complete Dense traversal fills the rank domain, the final layer
needs no expansion. The sample count reflects this only when all ranks
confirm domain exhaustion and their domain matches the reached count.

When a reference times out, its elapsed time through the last committed
layer is a lower bound. If a standalone traversal already finished faster,
`balanced` can use that traversal as the reference for other complete
pilots. Each optimization still needs its own matched control. The measured
comparison covers those full traversals only. The original reference
remains marked `unmeasured_baseline`.

For counts on multiple GPUs, direct cyclic-phase Push can compare two
owner maps over the compressed domain. The cyclic map assigns rank modulo
the GPU count. The interval map assigns consecutive ranges of ranks.
A bounded sample of the same transitions can schedule this comparison.
The interval plan needs a matching measured cyclic control and an
improvement in both native and post-start traversal time. Both maps
retain each distinct phase and bind the start to physical rank zero.

On supported cyclic Dense plans, a pair of devices can exchange ownership at a committed layer boundary. The old map stays active until both frontier banks and the visited plane are ready on the new owners. Direct XOR and mixed-radix Push also bind each receiver's rank decoder to the new logical owner at that boundary. Before considering another change, the planner waits for two expansions with the new map and for the projected number of layers needed to repay the observed transfer. Receipts include the ordered migration depths, cumulative bytes sent and peak staged allocation per rank. The selector requires a measured improvement over the same direct plan with migration disabled.

On a single host with two GPUs, large adjacent-transposition permutation workloads using three-bank atomic Pack4 and exact exchange start with eight shards and no more than 98,304 candidate states per producer tile. The runtime still admits the batch and shard geometry against available VRAM. The receipt records this choice under `startup_geometry`. The starting geometry comes from the physical S13 comparison and leaves measured Registry recipes, explicit geometry and full tuning in control.

Native ranks stay open across calls and reuse communicators and compatible allocations. Changing the graph invalidates input-specific data and changing layouts may require new allocations. Switching engines releases idle allocations when necessary. A controlled resource or time stop can preserve the completed prefix and allow a subsequent request. Losing a rank closes the generation.

To reproduce one geometry, pass `native_options` to `traverse()` or `--native-options` with a JSON object to `multigpubfs run`. Explicit options skip the throughput pilots. `capacity` is a hard per-rank bound on the next segmented layer for banked layouts, or on all visited states for a one-bank layout. `segment_rows` bounds the segment extent. `queue_capacity` and `owner_lanes` set requested caps for per-queue rows and active owner streams per rank. Live admission can use a smaller geometry, recorded in the run receipt.

Use `native_options={"transport": "compact", "packet_slots": 3}` to select three transmit and three receive slots per rank. Use `"packet_slots": 1` for one each or `native_options={"transport": "exact"}` for exact exchange. The same JSON works with the CLI's `--native-options` locally and on a cluster.

For inverse-closed permutation actions, the automatic Batch hash portfolio also considers retaining all visited states in one bank. The default hash recipe retains three adjacent layers. An all-visited plan qualifies as a measured winner only after the pilot exhausts the graph. The receipt checks the native bank count on each rank.

Eligible automatic traversal plans can compare exact exchange with compact exchange on the same graph and output contract. When a permutation action has duplicate successors throughout its reachable orbit, the hash portfolio can test the reduced generator set with either exchange. Constant position components are projected to identity so the reduced reversible graph remains eligible for rolling history. The selector checks which transport all ranks actually executed. In direct XOR pull on a power-of-two rank group, the kernel receives only the owner planes it can read when the peer set is sparse. The rank receipt records the selected exchange, receive workspace and payload.

With three slots, a separate stream packs outgoing data. NCCL waits for the pack event, and local NCCL completion releases the transmit slot. Each receiving shard has two independent input leases into the shared buffers. The unpacking stream can fill one lease while an owner stream processes the other. A receive event releases the NCCL endpoint. The packet and its receive credit stay live until every referenced shard has finished, including spill replay. For two-rank traversal with three slots each, the next packet can request a credit during the current send. The hub still grants it after both wire endpoints are free. Set `MGBFS_SEGMENT_PACKET_TX_PREOFFER=0` to disable early requests. The packet receipt records allocation, peak occupancy, early requests and owner overlap. Direct compact traversal defaults to one transmit and one receive slot. The segmented route launch uses three of each.

For lower-level launches, `MGBFS_SEGMENT_PACKET_RING_SLOTS` and `MGBFS_SEGMENT_PACKET_RX_SLOTS` set the slots separately.

`MGBFS_SEGMENT_PACKET_ROUTE_LOOKAHEAD=1` admits two producer slots. When both pinned metadata buffers are available, the next tile and its readback are queued before the CPU consumes the current tile. The packet receipt reports this path as `route_metadata_lookahead`.

```python
result = bfs.traverse("graph.json", preset="maxmemory", native_options={
    "memory_backend": "permutation_bitmap", "segment_strategy": "atomic",
    "bitmap_pack4": True, "shards": 8, "batch": 8192,
    "queue_capacity": 32768, "owner_lanes": 4,
})
```

For a standalone CUDA build, enable Pack4 with `-DMGBFS_EXPERIMENTAL_PACK4=ON`. The fresh bundled Linux wheel workflow enables it and checks the installed ABI. Pack4 supports atomic permutation bitmap with up to 16 positions at four bits per position. With the adaptive ABI, a smaller alphabet allows up to 64 positions for two symbols, 32 for up to four, or 21 for up to eight. When the binary advertises `graph_path_nearest_resident_v1`, the session keeps a dedicated local worker for forward `nearest` and reuses compatible device allocations. It releases the idle arena when switching to another engine.

For detected exact dihedral ranks, `maxmemory` considers a packed two-bit arena. Each field records an unseen state, one of the two frontier generations, or a retired state. `balanced` considers the existing three bitmap planes first and can use two-bit storage when the three planes exceed the live budget. Set `MGBFS_DIHEDRAL_BITS` to a width from `2` through `8`, or `packed3` to request a specific dihedral layout. Packed fields from 2 through 8 bits use the same traversal semantics. Width 3 keeps the three bitmap planes; use `packed3` for 3-bit fields. Fields never straddle a 32-bit word, so most odd widths have padding. For instance, six 5-bit fields occupy 32 bits. Wider fields carry the same four statuses in this implementation. The result records the chosen width in `orbit_storage_bits_per_state`. This setting controls BFS status storage per exact rank. Pack4 encodes state symbols independently. Exact cyclic and rotation/reversal ranks also support packed frontier status. Set `MGBFS_ORBIT_BITS` to a width from `2` through `8`, or `packed3` for dense orbit layouts. `MGBFS_DIHEDRAL_BITS` overrides that setting on the dihedral backend. With local automatic selection, the permutation actions generate orbit candidates. The selector compares eligible candidates against a generic reference on common completed layers within the startup budget. Short probes establish performance only for the measured work; exact rank codecs are admitted using structural checks. Automatic selection tries two bits first for `maxmemory` and three planes first for `balanced`.

The local selector derives distinct cyclic coordinate systems from the actual permutation generators. It can compare them with ranked Dense and with owner layouts proposed by the common graph sample. The native rotation kernel compiles adjacent exchanges into Lehmer digit updates when the exchange leaves the anchor fixed. All other moves retain the exact decoded step. Set `MGBFS_ORBIT_DIRECT_STEPS=0` to use decoded steps throughout. Ranked Dense with cyclic ownership and compact transport can expand independent position components directly in their exact product coordinates. Binary swap components use XOR masks. Other small components use bounded exact tables for the digits a generator changes. Remote packets carry destination-local IDs. Unsupported coordinate plans use the materialized expansion. On one GPU, eligible direct-ranked plans use the same generation with local owner delivery. They keep the exact bitmap and bounded producer tile, with no peer packet slots or packet control connection. With state archiving enabled, the runtime decodes each committed frontier into the existing bounded archive writer and reports the archived prefix separately if it reaches the disk limit. Set `MGBFS_DENSE_PRODUCT_RANK=0` for a controlled comparison.


The executable advertises separate capabilities for forward and bidirectional `nearest` and `window` through `key-info`. For a supported multi-GPU build, the segmented route engine uses compact packet exchange and exact owner indexes. Explicit `MGBFS_SEGMENT_NEAREST_V1=1` and `MGBFS_SEGMENT_WINDOW_V1=1` require those paths and at least two GPUs. A one-rank request for segmented nearest raises `NATIVE_PATH_SEGMENTED_NEAREST_REQUIRES_MULTIPLE_GPUS`, including when the session discovers the device count automatically. Leave the segmented flags unset for automatic selection. Setting `MGBFS_NATIVE_DISTRIBUTED_NEAREST=0` disables distributed native dispatch. A session raises `NATIVE_PATH_NO_COMPATIBLE_PLAN` when no exact path plan is available. If `window` proves the shortest distance but its next native workspace exceeds available VRAM, `INCOMPLETE` preserves the distance and witness with no confirmed output lengths. Both presets use the same exact route engine. The `maxmemory` route preset caps the native batch at 8,192 source rows. The batch limit does not guarantee that a particular query will fit.

A [dev63 comparison on two RTX 3060 GPUs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/a3ab7c45d4c1b8e921e3859b84c5f82f7b8f4887/docs/acceptance/2026-12-22-path-presets)
measured one warmed forward call per preset and query. The [reproduction script](../benchmarks/preset-capacity/paths.py)
uses the installed package. Run it from a fresh directory with two visible GPUs and the `search` extra installed.

| Request | Balanced API time | Maxmemory API time | Balanced peak MiB per GPU | Maxmemory peak MiB per GPU |
|---|---:|---:|---:|---:|
| Nearest, distance 24 | 0.686 s | 2.210 s | 1347 / 1345 | 1287 / 1285 |
| Window, distance 22, no extra steps | 3.334 s | 3.938 s | 1041 / 1041 | 823 / 823 |

Both presets found a shortest word in nearest. Both returned exactly the two optimal
label sequences in window and agreed on every rank's counts at all 23 lengths.
The measured API time excludes subsequent iteration over the returned paths.
NVML sampled device-wide usage every 5 ms. After warmup each GPU already held
885 MiB for balanced and 693 MiB for maxmemory. The difference in peak usage
therefore includes the cost of keeping the session ready. Neither request needed
a restart. Capacity beyond balanced and the slowdown of a recovery remain
`UNVERIFIED` for this comparison.

A [separate dev64 window test](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/846f9b689890c33ddbf5a4a4337a31d6ab7777d4/docs/acceptance/2026-12-22-window-pressure-dev64)
held 11,607,408,640 bytes per GPU in an external process throughout each call.
Both presets proved distance 22. Balanced stopped with `CUDA_MEMORY` after
building the window through length 21, with no output length completed.
Maxmemory selected a RAM-backed index before launch and returned both optimal
words at length 22. With 96 MiB less external pressure per GPU, both finished
in 3.764 s (balanced) and 4.219 s (maxmemory). Only this latter pair measures
the same complete work. These measurements cover forward queries on two RTX
3060 GPUs. They do not measure the cost of a restart.

## Profile Registry and Atlas

Pass `profile_registry` and `profile_registry_sha256` to `open_session()`, or use `--profile-registry` and `--profile-registry-sha256` with `multigpubfs run`. A GitHub commit URL or release asset requires a SHA-256 pin. Private GitHub release URLs use the local authenticated `gh` session when anonymous access is denied. The same pin reuses the verified cached bytes in offline mode. Set `MGBFS_PROFILE_REGISTRY_OFFLINE=1` to disable downloads. Explicit native options take precedence.

An explicitly requested catalog must load and pass verification. A failed
pin or an import deadline stops selection on all ranks. A valid catalog
without a matching recipe still allows live selection.

Use `multigpubfs profiles import URL --sha256 PIN --timeout 30 --output PATH` to warm the cache before opening a session when a private release download takes longer than the automatic startup budget.

Run `multigpubfs profiles import URL --sha256 PIN --timeout 30 --activate` once to use a pinned GitHub catalog in future local and cluster sessions. The coordinator reuses the verified cached catalog, including offline. Use the same `MGBFS_PROFILE_REGISTRY_CACHE` for activation and execution if you override the default directory. Explicit API and environment settings take precedence. A missing or invalid cache falls back to live configuration and tuning.

Catalog recipes match an exact graph, the ordered devices and topology, driver versions, and the native executable and CUDA library hashes. Multi-GPU replay requires topology with a verified physical slot for every rank. Older catalogs remain readable and auditable. Multi-GPU profiles based on raw topology text or legacy cluster placements are advisory. `balanced` tries measured recipes from both presets in speed order. Live admission can reject a saved recipe when the available memory or planned geometry changes. The receipt records the requested preset, the preset used to replay the selected recipe, and whether the runtime used the measured geometry.

`MEASURED_FULL_BFS_HISTORICAL_BOUND` identifies a full historical `maxmemory` comparison against the fastest live-admitted `balanced` recipe in the same recorded pressure namespace. The receipt names the baseline evidence and both backends. The status requires matching physical GPU slots in rank order, NCCL overrides, and the selected recipe's runtime geometry. A local multi-GPU pair also requires the SHA-256 of the resolved NCCL library for both recipes. A slot-bound local recipe with no recorded NCCL library hash can still be live-admitted with `UNVERIFIED` timing. An explicit `NCCL_CONF_FILE` also leaves the timing unverified. The ratio comes from the historical runs.

Use `multigpubfs profiles export --help` to add an independently verified pair of full runs to a catalog. For runs whose normal state samples truncate a terminal layer, set `MGBFS_PROFILE_TERMINAL_EVIDENCE_DEPTH` to the expected final depth for both arms. A matching native build captures up to 768 KiB of complete terminal evidence, bound to the report by SHA-256. For audited publication, run `multigpubfs profiles publish-github --help`. It checks the evidence and uploads a content-addressed catalog to an existing release, then returns its URL and verified pin.

For an export from a local multi-GPU run, pass `--topology` a JSON object containing `local_topology` (the `nvidia-smi topo -m` matrix), `topology_devices` (the physical GPU indices in rank order), and `network` (the NCCL overrides hashed by `nccl_profile_network`). A singleton export also accepts raw topology text.

For a cluster export, pass the coordinator's `launch.json` as `--inventory` and give `--topology` a JSON file with a `rank_metadata` array in global rank order. On each rank, `multigpubfs.profile_selection.cluster_rank_hardware(os.environ, socket.gethostname(), device=device)` captures the host, GPU topology, driver, NCCL overrides, and the physical `GPU<n>` index in `topology_device`. Each rank submits its physical index even when it equals the local CUDA ordinal. Capture both arms with the same rank placement and memory pressure. Export checks the original hostnames and devices against both reports and the ordered hardware against both launch files. The catalog key distinguishes ranks on the same host from ranks on multiple nodes.

To export a pair that saved all states, use `multigpubfs profiles export
--save-all-states`. The exporter needs read access to all rank archives and
memory for the packed records of one layer. It checks the original states
against an independent oracle. Archive entries in schema 4 are separate from
counts-only recipes. Older entries remain eligible for counts only. A hit
still requires live memory and archive admission. An automatic `maxmemory`
request retains its recovery options even after a Registry hit.

If a local retry passes the memory check but loses headroom before its
first layer, `maxmemory` records the refusal and checks the next plan
within the original deadline. It requires an untouched private output
directory or evidence that all workers have retired. Unverified writes
stop recovery and preserve the best committed prefix.

From the source checkout, add `--registry-evidence` to the existing preset benchmark to generate a catalog from the same two runs.

```bash
python -m scripts.benchmark_segmented_presets --n 13 --devices 0,1 \
  --registry-evidence --output /path/outside/checkout/s13
```

`pair-1/profile/registry.json` and its `evidence/` directory are written after complete terminal verification, physical VRAM sampling on every rank and a full traversal within the applicable slowdown limit. The ordinary limit is 4x. Up to 10x is allowed only when the maximum candidate peak, including per-device baseline drift, is at most half the reference peak. A full-run peak cannot justify the higher limit for a shorter window. Read `pair-1/comparison.json` for the export status and SHA-256 pin. Use `--pressure-mib` for a held allocation. Profiles measured under that pressure are eligible only under the corresponding `MGBFS_PROFILE_PRESSURE_NAMESPACE=cuda_warmed_allocation:<bytes>`.

Combine catalogs exported by independent runs with `multigpubfs profiles merge --registry registry.json --evidence-dir evidence --from run-profile/registry.json run-profile/evidence`. Repeat `--from` to add more bundles. The command checks the evidence for every resulting entry, and `profiles publish-github` publishes the combined catalog under a new SHA-256 pin.

Install `multigpubfs[atlas]` and call `publish(result, token=token, author="Ivan")` from `multigpubfs`. The returned receipt names the immutable Atlas revision. Set `include_incomplete=True` to publish a partial result. A subsequent upload can advance the proven coverage and preserves the earlier finalized lengths.

## Native request path

1. The session normalizes the graph and query in [api.py](../multigpubfs/api.py). Traversal memory policy is shared in [memory_admission.py](../multigpubfs/memory_admission.py): `TraversalRequest` pins the lossless graph/start, output contract, negotiated capabilities, overrides, ordered rank inventory/topology, limits and existing absolute selection deadline. `preliminary_traversal_candidates()` screens the same ordinary Dense and cyclic/prime/affine coordinate catalog for local and external sessions, then `PreliminaryTraversal.compile()` composes the existing exact recipes. Inventory acquisition remains lazy. Unsupported codecs are excluded before probing the remaining plans. These storage/domain screens do not replace final native workspace admission. [launch.py](../multigpubfs/launch.py) drives local allocation and launch. [cluster.py](../multigpubfs/cluster.py) collects external-rank capabilities and memory inventory before distributed admission. Native rank plans bind the graph and effective geometry. The launch checks executable and CUDA library identity across the group.
2. The [segmented runtime](../crates/mgbfs-runtime/src/segmented_distributed_native.rs) partitions the frontier and exact visited state by owner. [Storage](../crates/mgbfs-runtime/src/segmented_distributed_native/storage.rs) grows rank-local segments, prepares owner descriptors and reclaims empty extents. [Packet exchange](../crates/mgbfs-runtime/src/segmented_distributed_native/packet.rs) carries remote work in bounded slots. [Layer commit](../crates/mgbfs-runtime/src/segmented_distributed_native/layer.rs) publishes completed layers after delivery and owner processing. The [hash index](../crates/mgbfs-runtime/src/segmented_distributed_native/hash_index.rs) bounds the searched series in the sorted segmented hash path and preserves exact state comparison.
3. [Segmented nearest](../crates/mgbfs-runtime/src/segmented_distributed_native/nearest.rs) records one parent for each newly admitted state. Bidirectional search expands complete layers, checks the opposite visited index at the owner, and proves the shortest distance before returning the witness. Bidirectional matrix queries retain goals outside the verified reversible domain in the deduplicated target list. Those goals are unreachable from the validated start.
4. [Segmented Window](../crates/mgbfs-runtime/src/segmented_distributed_native/window.rs) proves the nearest distance, stores layer-scoped states and retains every incoming generator ID in rank-local CSR. [Lineage readback](../crates/mgbfs-runtime/src/segmented_distributed_native/window/lineage.rs) hands completed copies to a bounded [background writer](../crates/mgbfs-runtime/src/path_csr/writer.rs). CUDA can reuse an edge tile after the copy, while the writer retains its host slot through the last CPU read. The layer becomes available after writing and merging finish. The cluster enumerator streams Parquet and fetches the CSR blocks it needs from [owner ranks](../multigpubfs/path_window_files.py). The receipt distinguishes the proven distance, committed lineage depth and last fully written result length.

## Existing GPU allocations

Put the Python code above in `pipeline.py`. Use a shared checkout or the same installation on all ranks. Set `gpus` to the total allocated rank count, or omit it. The coordinator executes the script on rank 0 and dispatches the sequential calls to active workers. When automatic selection certifies an XOR distance formula for a path query, rank 0 writes the standard Parquet result on its own and the GPU workers wait for the next command. The report records `backend="analytic_xor"`.

```bash
srun --ntasks="$SLURM_NTASKS" --gpus-per-task=1 python -m multigpubfs cluster pipeline.py
```

For a thin wheel on a fresh cluster, run `python -m multigpubfs prefetch --sm universal --timeout 1200` once per node before timing the first query. This keeps library downloads outside the search deadline. A device-specific cache alone does not prepare the universal build used by external ranks.

With `torchrun`, invoke the following command on each allocated node with the appropriate node ordinal and the same master address. `GPUS_PER_NODE` is the number of local ranks that torchrun starts.

```bash
torchrun --nnodes="$NODES" --node-rank="$NODE_RANK" --nproc-per-node="$GPUS_PER_NODE" \
  --master-addr="$MASTER_ADDR" --master-port=29500 -m multigpubfs cluster pipeline.py
```

The launcher derives four ports from `MASTER_PORT` for the session, native control, path collectives and packet control. Override them with `MGBFS_SESSION_PORT`, `MGBFS_CONTROL_PORT`, `MGBFS_PATH_PORT` and `MGBFS_SEGMENT_PACKET_PORT` when required by the allocation. `MGBFS_CONTROL_TOKEN` can be passed via the scheduler environment. Rank-local directory paths need not match. Only rank 0 publishes output. Native segmented traversal across hosts requires a matching executable advertising `segmented_network_agreement_v1`. Older runtimes can use `balanced` through the external legacy backend. The segmented path weights ownership by admitted per-rank rows after transport setup.

Every external rank of a thin-wheel installation selects the package's pinned universal CUDA library. Each rank checks support for its visible devices. For offline jobs, run `python -m multigpubfs prefetch --sm universal --cache /path/to/cache` in advance and set `MGBFS_NATIVE_CACHE` and `MGBFS_NATIVE_OFFLINE=1` on every rank. Use the same installed package everywhere. An explicit executable or a wheel with a bundled native runtime uses the supplied build, whose native binaries must also match across ranks and support every participating GPU.

With a compatible packet transport ABI on every rank, the cluster can select compact transport for `maxmemory`. Explicit transport options can override the preset. The packet port defaults to `MASTER_PORT + 4`. Use `MGBFS_SEGMENT_PACKET_CONTROL_ADDR` to supply a numeric address reachable from every rank, and `MGBFS_SEGMENT_PACKET_BIND_ADDR` to override the rank 0 listen address. To compare with `exact_exchange`, set `MGBFS_SEGMENT_EXACT_EXCHANGE=1` without an explicit packet address.

Set `lineage_dir` for scratch storage, `max_lineage_bytes` to cap indexes and temporary files together, and `lineage_cache_bytes` to cap cached file blocks. In a native cluster run, owners use the requested directory when they verify access to the coordinator's copy and can create their own scratch directory there. Other owners use their local cluster scratch. The receipt records the committed CSR size, peak scratch bytes, peak cached payload and the last fully written length. Native cluster receipts also report remote read requests and payload bytes. The total process RAM includes cached file blocks, search, sorting, and result writing. The explicitly selected Torch backend builds the disk CSR on rank 0 from bounded metadata chunks.

## Physical acceptance

- **Exact routes on one host, two RTX 3060 GPUs.** Forward and bidirectional nearest and Window passed on the segmented engine. Each Window mode matched all 364 CPU-oracle words with four owner shards. The pressure run committed 3.37 GB of CSR with a 799 MiB conservative rank-0 RSS bound and 3.01 MB of remote block reads. The result kept full coverage through length 25 after stopping partway through length 26. A separate injected loss of rank 1 during Window lineage closed the generation and the next query was rejected. [Nearest](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/52048f4/docs/acceptance/2026-11-25-segmented-nearest-public) В· [Window and rank loss](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/1ed6651/docs/acceptance/2026-11-25-segmented-window)
- **Automatic S13 presets on two RTX 3060 GPUs.** Both public Pack4 presets on `d1e6b44` exhausted all 79 exact layers and matched the full last two state sets with 2,048 MiB held on each card. `maxmemory` took 2.585Г— the native BFS time overall and 2.504Г— on depths 34вЂ“44. The sampled full-command peaks were 7,121 and 7,075 MiB per GPU for `balanced` and `maxmemory` respectively. From 30 seconds after the first sample, the corresponding peaks were 7,121 and 5,663 MiB per GPU. The samples include the held memory. A later automatic two-bank startup check covers only depths 0вЂ“20. [Full automatic pair](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/bce7da7/docs/acceptance/2026-11-25-vast-2h/s13-automatic-presets) В· [Two-bank startup](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/5667fbb/docs/acceptance/2026-11-25-vast-2h/s13-two-bank-startup)
- **Compact transport, Pack4 and bounded hash on two RTX 3060 GPUs.** S12 exact exchange and compact TX3/RX3 both completed. Compact used 8.92 MB of transport allocations per rank versus 25.17 MB and took 53.172 s versus 56.057 s. On full S13, direct-ordinal Pack4 reduced sampled physical peak from 7,404 to 6,268 MiB per GPU and native BFS time from 913.275 to 863.660 s relative to bitmap SoA. On the separate wide hash workload, the measured p95/p99/maximum checked series on misses were 37/45/59 for both the rebuild and append-capable implementations. [Pinned builds and paired runs](https://github.com/TryDotAtwo/MultiGPUBFS-archive/blob/26ff04f/docs/acceptance/2026-11-24-native-core/README.md)
- **Automatic balanced S13 on two T4 GPUs.** A cold public request selected eight shards, four owner lanes per rank and Pack4. It completed all 79 exact layers and both full terminal sets in 1,204 s of native BFS. Device-wide VRAM peaked at 7,539 MiB per GPU including a 2 GiB held allocation. [Automatic startup acceptance](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/bc0ef76/docs/acceptance/2026-11-25-s13-automatic-kaggle)
- **S13 exact versus Compact TX3/RX3 on two T4 GPUs.** Both warmed runs committed all 79 exact layers and matched both full terminal sets on `406913f` with 2 GiB held per GPU. Compact took 904.314 s versus 1,149.954 s overall and 432.460 s versus 553.378 s on depths 34вЂ“44. Transport allocations fell from 37.75 to 10.24 MB per rank. Both carousels reached three occupied slots and filling and processing shard buffers overlapped on both ranks. The effective tile ceiling was 4,096 for exact and 8,192 for Compact. [Matched transport recipes and raw receipts](https://github.com/TryDotAtwo/MultiGPUBFS-archive/blob/92d5bbde35e997582676f5be52a6a9269efe3e1a/docs/acceptance/2026-11-25-s13-transport-t4/README.md)
- **Two physical nodes, one RTX 3060 per node.** A pinned `d1e6b44` build verified exact traversal, forward and bidirectional routes, and owner-held Window CSR over NCCL Socket with private SSH forwarding. A focused reconnect check used `2f1ac1c`. Physical multi-host performance and the latest integration revision in that topology remain unverified. [Two-node receipts](https://github.com/TryDotAtwo/MultiGPUBFS-archive/tree/a061a39/docs/acceptance/2026-11-25-vast-2h/two-node)

## Reproduce the checks

```bash
python -m scripts.benchmark_segmented_presets --n 13 --devices 0,1 \
  --output /workspace/s13-presets
python -m scripts.benchmark_segmented_presets --n 12 --devices 0,1 \
  --packet-control-addr 127.0.0.1:29761 --output /workspace/s12-transport
```

`--pressure-mib` keeps an initialized CUDA allocation on each selected GPU throughout both legs. `--segment-budget-bytes` caps only the segmented storage. Full S13 and depths 34вЂ“44 have separate verdicts. Use `--max-depth 44` for the fixed heavy window only. The benchmark writes native rank receipts and checks exact terminal state sets on exhausted runs. The benchmark exercises explicitly selected recipes. Its verdicts do not change public preset selection.

`python -m scripts.benchmark_path_lineage_pressure --help` lists the window pressure test. It uses adjacent swaps and a strictly increasing counter. Its independent oracle checks the CSR byte range and the exact route output. The acceptance requires the committed CSR to be at least twice the declared rank 0 RSS budget and the measured rank 0 peak bound to stay within that budget. Run the script through `multigpubfs cluster` to exercise native reads from owner ranks. Put the lineage directory on the GPU host's scratch disk.

For packed HASH, workers advertising
`segmented_affine_packed_rooted_box_v1` may additionally compile the
rooted independent coordinate box of any uniform canonical modulus,
including prime moduli, up to the existing packed physical dimension and
digit ABI. This is a closed box, not a claim of a full reachable orbit.
The tagged Dense program limit is unchanged for Dense; packed admission
uses the negotiated packed program limit and live host/device checks.
When a finite-domain projection offers several independently certified
charts, the capacity comparison retains actual per-rank geometry for
each acquired chart and the shared baseline. It does not equate a lower
key bit count with a measured speed improvement. Unacquired proofs and
the broader native catalog remain explicitly deferred.

Workers advertising `segmented_affine_packed_rooted_sparse_v2` offer a
compact rooted box certificate with the exact origin, pivots and
label-ordered changed delta rows encoded as a little-endian binary
program. The host compiler and worker independently derive the same
program and digest. The packed device arrays and archive decoder
remain unchanged. This path does not retain a dense affine span for
optional inverse/retirement proofs: the exact full-history fallback
remains available. Unknown host headroom admits only a compact payload
within the historical bounded allowance; larger proof allocations
still need known live resources.

The compact rooted sparse worker can derive positive-return history
certificates without reconstructing dense affine coordinates. At actual
hard extent pressure it tests sparse homogeneous operator powers,
acyclic nilpotence over the exact residue ring and explicit inverse
pairs. Only a finite bound for every active route allows the existing
age-based exact reclamation path. Unknown/declined bounds preserve full
history. See `research/astra-frontier-retirement/sparse-return-operator-certificates.md`.

Compact rooted sparse coordinates also support noninvertible future
history through exact modular product-coset covers of all active
labelled suffixes. A fixed common cover that cannot clear a sealed page
may be refined to an independently checked disjunction of label product
images under hard extent pressure. The fixed union has a fresh scan
generation. Blind/unknown covers retain exact full history. See
`research/astra-frontier-retirement/sparse-product-future-cosets.md`.

The packed future detector validates each complete key once. A cover
branch whose physical bound is at least the proven residue modulus
requires no repeated range scan; genuine narrower bounds still use the
same exact range test. This reduces unnecessary reads for sparse union
covers without changing their membership or admission contracts.

A compact product/union fixed point can be blind to correlations.
Under hard extent pressure, after the cheap cover no longer offers an
unscanned page, a streamed homogeneous module span can reuse the fixed
product seed and detect arbitrary linear correlations modulo the exact
ring. It borrows the current delta CSR, stores no dense generator
collection, and replaces the prior cover only after a strict checked
contraction and fresh scan generation. See
`research/astra-frontier-retirement/streamed-packed-future-span.md`.

A fixed common streamed module can be full despite each label having
its own correlated image. At hard extent pressure the compact worker
may retain the exact union of per-label image constraints, binding a
fresh generation and all active labels. With a certified full source
and unchanged physical rows, each labelled image is solved on the
actual changed-row block and lifted/checked through the borrowed CSR;
other labels use the exact generic module form. See
`research/astra-frontier-retirement/streamed-correlated-label-union.md`.

If the checked fixed product is exactly the whole residue box, a
full-source local label union may be admitted directly before any
ambient dense module basis. The actual maximum changed-row dimension
prices its transient solve, distinct from the retained checked receipt.
A full-image label proves no all-length ambient future-target
exclusion; other exact history routes remain available. See
`research/astra-frontier-retirement/direct-local-full-source-union.md`.

A compact ambient cover may be blind to the actual root. When its
other exact covers are exhausted at hard extent pressure, the worker
can derive the least invariant homogeneous module of the actual
packed root and stream the same exact future image/label-union proof
from level zero. A proven full-image label on a full box rules out
this particular all-length target exclusion. See
`research/astra-frontier-retirement/packed-root-invariant-module.md`.

The negotiated compact `matrix-rooted-synchrony` chart uses a stable
partition of root-relative modular deviations (including a zero
class), not equal physical roots. Actual labelled coefficient sums
and displacements determine the partition; exact sparse transitions
and the composed physical decoder use the same native packed ABI.
The support-only and general module routes remain available. See
`research/astra-frontier-retirement/root-relative-synchrony-chart.md`.
