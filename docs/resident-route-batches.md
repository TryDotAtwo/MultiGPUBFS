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
