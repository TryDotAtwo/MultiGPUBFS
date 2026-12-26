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

## Choosing the next measurement

[Inspecting an installed run](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51982363993)
showed that both full and delta transition programs survived admission.
An early return after proving the HASH lower bound left the actual
arithmetic choice unmeasured. A comparison across different presets
would also change the queue layout and startup behavior.

The automatic balanced counts path now offers both a registered
arithmetic substitution and a change of tile size when admissible.
A template is eligible by its exact coordinates, ordered labelled
actions, generation semantics, frontier, ownership map, route and
compiled certificate. A compiler returning the same dense program
does not create a new candidate. Replacing a generator must retain
the complete cyclic control of any measured interval map. On every
rank the arithmetic trial must reproduce the certificate, admission,
producer shape, effective queue limit, wire protocol and worker state
of the comparison apart from the selected transition program.

For each matched option, use the incumbent's disjoint block costs in
the [predictive replay model](affine-owner-intervals.md#price-after-a-storage-proof).
Pay for every required control. Compare the smaller net value over
the pooled and reset scenarios and require both to cover the cost
within the caller's actual remaining budget. With no observations of a
new effect the predictive model may tie. In that case prefer the smaller
projected additional workspace. Program size follows the serialized
word count and the route estimate uses the measured rank workspaces.
No bytes-to-time coefficient or hardware name enters this choice.
A route enlargement must reduce the wave-count lower bound projected
on actually expanded layers. That projection assumes that the measured
active fraction persists. It is a scheduling hypothesis.

Trials share a committed stop. For promotion, consider the same split
nearest half the expanded work with positive time on both sides in
both runs. With the scale prior d(rate)/rate for exponential cost, the
predictive probability of exceeding cost y is (s/(s+y))^k. At equal
observation count k this is increasing in s, the sum of the observed
per-input costs. A smaller s gives a smaller expected time truncated
at any common positive horizon. Require that ordering with both blocks
pooled and with the last block alone, plus a strict measured improvement
in the native clock and in commits after startup. The two scenarios do
not require odds for how long the current phase lasts. They cannot
certify the unobserved part of the graph.

Recompute the available changes from the winner after each observation.
A given group and batch is never purchased twice. Larger admitted tiles
are bounded by the measured work and native producer limits. The
registered programs are finite. A failure to reproduce a group stops
the experiment with the last usable winner. The ordered evidence is
in `resident_experiments`. The first attempt and any subsequent
promotions are reflected in `program_experiment` and
`route_batch_experiment`.

## Installed program selection on a different action

[Run 51984604883](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51984604883)
compared the public [dev77 wheel](https://github.com/TryDotAtwo/MultiGPUBFS/releases/download/native-runtime-cli-603662d06bf6/multigpubfs-0.2.0.dev77-py3-none-any.whl#sha256=b34b369e64a7d4a8442a794e6ae3bad2b8b4a0bb9d954a6b60aa772dc1bb19eb) with the
[Python selector at f137ee4](https://github.com/TryDotAtwo/MultiGPUBFS/tree/f137ee4198bb92756f79075003885f6d8f536e78).
The [public measurements](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/78ec1af902e9e2500f382ed3da9605cd3a6b00c8/runs/capacity-controller-51984604883)
come from a single warm pair on the same two RTX 3060 devices. Both
wheels loaded identical released CLI and kernel bytes. Each call went
through CayleyPy 0.2.0, `CayleyGraph.bfs` and `open_session` with
`balanced` and automatic selection. The action was UT(5,11) with
eight labelled generators and 25,937,424,601 states.

| Measured quantity | dev77 | f137ee4 |
|---|---:|---:|
| End-to-end API, s | 216.118 | 139.495 |
| Selection, s | 6.464 | 14.487 |
| Native BFS including transport, s | 208.060 | 123.287 |
| Native M states/s | 124.663 | 210.382 |
| API M states/s | 120.015 | 185.938 |
| NVML peak per device, bytes | 8,987,607,040 | 9,849,536,512 |
| Simultaneous NVML sum, bytes | 17,975,214,080 | 19,699,073,024 |
| Remote row payload, bytes | 110,035,409,728 | 110,035,409,728 |
| Submitted NCCL sends | 18,101 | 18,101 |

The end-to-end speedup was 1.55×, with a 1.69× native speedup.
Both production runs have the same 1,045,549 admitted parents,
522,774 queue limit, interval owners and communication volume. The
selected instruction program changed from full affine evaluation to
sparse corrections of the identity. Both finished by frontier exhaustion
at depth 23. All 24 counts and the complete eight-row terminal sample
agree. The orbit order and independent early-layer checks are separate
evidence. The projection has radius 20, so it cannot certify the full
terminal set here. The comparison does not establish universal speed or
the performance of other devices.

The first replay won at the original batch. On that matched prefix,
the estimated net savings ranged from 89.60 to 93.10 s under the two
scenarios. The realized end-to-end gain over the released policy was
76.62 s. These are different interventions. The forecast prices an
opportunity to test a program, while the release comparison also charges
the later trials. The selected wider route won, switching back to full
affine arithmetic lost, and a further expansion to 1,320,723 parents
improved the pooled estimate but worsened the recent one. The last
trial requested additional workspace and lost. NVML bounds the peak
of the complete call and by itself cannot attribute it to one trial.
The ordinary report keeps `FIXED_DOMAIN_CAPACITY` and speed
`UNVERIFIED`. The full paired timings above came later and were never
available to the selector.

[Instruction inventory](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51985207867)
and its [resolved symbols](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/51985444926)
identify 72 registers and a 256-byte stack for the released SM86
`dense_prepare_product_ranks<true, true, false>` function versus 58
registers and a 256-byte stack for its cyclic variant. Static LDL/STL
instructions in these linked functions alone give neither spill costs
nor a time breakdown. Both mixed-radix arithmetic programs used the
same interval kernel entry.
