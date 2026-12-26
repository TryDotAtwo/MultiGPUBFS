# Route batches after a resident capacity proof

A [previous two-GPU measurement](resident-capacity-recovery.md) recorded
174,762 admitted parents per rank but only 87,381 as the final queue
limit on **both** ranks. Neither rank recovered a larger batch.
[Reading the archived rank receipts](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51978369811)
also gave 524,286 records per destination queue. The traversal submitted
253,725 peer sends. Those observations justify considering a change in
wave count. They do not establish how much of the elapsed time was
limited by communication or host dispatch.

## Where the cost comes from

A thread expands one parent into one rank ID per generator. The compact
direct path forms destination packets using the actual owner map. Its
producer can hold more records than any one destination queue. In
particular, an even split across all destinations can fill all queues
exactly. Any skew then causes a retry before publication. The native
producer discards the speculative tile and reduces its source batch.
There is a drained-layer recovery policy. In the archived case, after
halving, its half-capacity condition required a perfectly even split of
all children on every full tile. This is specific to that queue geometry.

Changing the owner map can substantially decrease remote bytes while
increasing local queue pressure. A wider batch may amortize dispatch
and collective overhead. Its workspace and synchronization costs can
also negate the saving. These effects require separate observations.

## A bounded experiment in the ordinary API

Automatic local `balanced` counts may compare a larger batch after
`PROFILE_HASH_FOOTPRINT` has proved that the reference HASH layout
cannot fit and the direct coordinate planes are resident. An explicit
queue or batch, a partial rank receipt or a change of worker generation
cannot force this trial. A counts pilot that already exhausted the graph
still follows the completed-result policy. This experiment does not spend
the capacity preset's memory headroom to seek throughput.

1. At a committed layer, record the actual transport, queues, route
   scratch, frontier workspace, spill and plane allocation on each rank.
   Use only expanded layers. Require an observed layer larger than the
   sum of the live source tile limits.
2. Subtract the fixed planes, storage, control allocation and reserve
   from current free bytes. Project the measured workspace linearly as a
   function of admitted batch size. Intersect the rank limits with the
   native signed producer range, admitted plan capacities, largest
   possible owner and largest measured source layer. This gives one
   proposal. The linear model can overcount shared bytes or miss
   allocator discontinuities. The actual native admission is mandatory.
3. Price the whole comparison using the [two cost scenarios](affine-owner-intervals.md#price-after-a-storage-proof)
   at this call's measured rates. Count an improvement of the incumbent
   once and charge each necessary trial at the larger of its measured
   wall time and its predicted charge. Skip when either scenario
   cannot cover its costs or the caller's remaining deadline.
4. Replay exactly the observed cohort under the same HASH stopping
   condition. Keep a warm communicator group pinned when the original
   probe was resident. If the comparison started isolated, retain
   isolation. At the larger batch, compare any alternative ownership
   against its canonical control at that same batch. Keep the original
   selection on a refusal, timeout, incomplete cohort or receipt change.
   A mismatch of overlapping layer counts is a correctness error.
5. Require larger effective queues, source tiles and producer buffers,
   matching arithmetic, worker state, owners and wire policy, and better
   native and post-start commit timings. Compare the new winner with
   the original winner and with its own earlier layout. A prefix result
   leaves full speed `UNVERIFIED`. Recheck the chosen launch geometry
   and active storage during production.

The selection records `route_batch_experiment`, including the scenario
charges, proposed batch, decision and alternate cohort. The public API
clock includes all attempts. The native clock covers the returned BFS.
A speed claim needs the same full graph, start, contract, hardware and
software inputs on both sides of a measured comparison.

## Native admission and full comparison

The [first installed planning check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51979819594)
returned `REQUESTED_BATCH_EXCEEDS_ADMISSION`. Automatic HASH planning
had already consumed almost all available memory for a provisional
history capacity. Enlarging only the queues while preserving that
implicit capacity could not fit. For a segmented dense traversal,
the native planner now charges the requested larger queues inside the
capacity search and recomputes the cuts from the new capacities. It
still checks the requested batch and the per-rank budget, independently
of the actual resident plane allocation. User-pinned capacities, path
search, sorted history and GEMM retain their own admission rules.
[The installed CPU check](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51980350019)
covered unequal free-memory budgets.

[Run 51980751640](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51980751640)
compared 7138c70 and 603662d with one Rust executable, one SM86 shared
library, one physical pair of RTX 3060 GPUs and the same warmup.
The control includes the native admission change and the earlier Python
policy. The candidate also keeps the pilot communicator generation
consistent and offers the wider batch. Both ordinary balanced counts
calls selected direct affine Push with interval ownership. See the
[paired evidence](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/4f00995a52d857160d54a4acf09fe689ef542b67/runs/capacity-controller-51980751640)
and [extracted counters](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51981861317).

| Metric | Control | Candidate |
| --- | ---: | ---: |
| Admitted parents per rank | 174,762 | 2,039,962 |
| Final source tile limit | 87,381 | 1,019,981 |
| Queue records per destination | 524,286 | 6,119,886 |
| Remote payload bytes | 19,932,845,456 | 19,932,845,456 |
| Peer sends | 19,302 | 1,804 |
| Submitted metadata bytes | 154,416 | 14,432 |
| Device-wide peak GB per GPU | 5.870 / 5.870 | 8.419 / 8.419 |
| Simultaneous peak GB, 5 ms NVML sampling | 11.741 | 16.839 |
| All probes, seconds | 7.804 | 5.564 |
| Native BFS, seconds | 80.648 | 63.996 |
| API, seconds | 89.854 | 71.061 |
| Native million states/s | 274.828 | 346.340 |
| API million states/s | 246.671 | 311.906 |

Before attempting the wider cohort, pooled and reset assumptions gave
positive net estimates of 31.23 and 26.16 seconds at forecast growth.
The new process retained the same resident group throughout. Its native
interval prefix through depth 18 took 0.513 s with the original batch
and 0.460 s with the wider batch. Full native time saved 16.652 s and
end-to-end time saved 18.793 s relative to the control. Both model
scenarios were optimistic. The forecast is not a timing guarantee.
The measured API result includes communicator reuse, so this pair does
not identify the separate contribution of reuse.

Both exhausted UT(4,53) from the identity with 22,164,361,129 states.
All 79 layer counts and the sets of 1,000 bounded terminal samples agreed.
The independent prefix enumeration and antipode checks also passed.
The larger queues cost an additional 2.549 GB per card at sampled peak.
This is a time versus space trade on an admitted problem. The result
does not establish higher capacity, maxmemory performance, an effect on
a different graph, or inter-node performance.
